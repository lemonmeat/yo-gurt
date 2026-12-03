"""The grasp, one of two ways (grasp.mode in config/robot.yaml):

act       GraspPolicy: an ACT policy trained with LeRobot on leader-arm demonstrations. Input is exactly what
          the demonstrations recorded (the wrist picture and the six joint positions); output is the next joint
          target. The camera name and picture size come from the trained policy, so a policy trained on a
          dataset recorded outside the Lab (e.g. with `lerobot-record`, camera "Wrist" at 640x480) runs too.
scripted  ScriptedGrasp: no learned policy. The same demonstrations, turned into a lookup table by
          yogurt.train.grasp_table: where the cup sat in the wrist picture at the survey pose -> the path the
          arm took. The paths of the takes whose cup sat nearest are blended and replayed.

The arm's own safety limits apply to whatever either of them sends.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .arm import BODY, JOINTS


def wrist_image(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """The wrist frame as demonstrations and the policy see it: RGB at width x height. A frame of another
    shape is centre-cropped to it first (a 16:9 frame for a 4:3 policy loses its sides, not its proportions),
    as a camera asked for that shape would do."""
    h, w = frame.shape[:2]
    if w * height > h * width:      # too wide: trim the sides
        keep = round(h * width / height)
        frame = frame[:, (w - keep) // 2:(w - keep) // 2 + keep]
    elif w * height < h * width:    # too tall: trim top and bottom
        keep = round(w * height / width)
        frame = frame[(h - keep) // 2:(h - keep) // 2 + keep]
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


class GraspPolicy:
    def __init__(self, folder: Path, cfg):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.cfg = cfg
        self.device = torch.device(cfg.models.act_device)
        self.policy = ACTPolicy.from_pretrained(str(folder))
        # Re-plan from a fresh picture every n_action_steps instead of the trained default (often the
        # whole chunk): the rest of each predicted chunk is thrown away. A list shrinks the step count with
        # each re-plan (long open-loop moves while far away, more frequent looks near the cup); its last
        # value repeats for every later chunk.
        steps = cfg.grasp.n_action_steps
        self.schedule = [int(s) for s in (steps if isinstance(steps, list) else [steps])]
        chunk = self.policy.config.chunk_size
        if not self.schedule or not all(1 <= s <= chunk for s in self.schedule):
            raise ValueError(f"grasp.n_action_steps is {steps}: each value must be between 1 and the policy's "
                             f"chunk_size {chunk}")
        self.reset()
        self.policy.to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=str(folder),
            preprocessor_overrides={"device_processor": {"device": self.device.type}},
        )
        cameras = self.policy.config.image_features
        if len(cameras) != 1:
            raise ValueError(f"the grasp policy must take one camera (the wrist), not {list(cameras) or 'none'}")
        (self.camera, feature), = cameras.items()   # e.g. "observation.images.wrist"
        _, self.image_height, self.image_width = feature.shape   # channels first

    def reset(self) -> None:
        """Call before each grasp attempt: forget the previous attempt's planned actions and restart the
        step schedule."""
        # LeRobot sizes the action queue from n_action_steps on reset: size it for the largest step count.
        self.policy.config.n_action_steps = max(self.schedule)
        self.policy.reset()
        self.replans = 0      # chunks predicted so far in this attempt
        self.steps = self.schedule[0]   # steps run from the current chunk

    def act(self, frame: np.ndarray, joints: dict[str, float]) -> dict[str, float]:
        """One control step: wrist frame (BGR, as the camera gives it) + joint positions -> joint targets."""
        from lerobot.common.control_utils import predict_action

        if not self.policy._action_queue:   # this step predicts a new chunk: take the next step count
            self.steps = self.schedule[min(self.replans, len(self.schedule) - 1)]
            self.policy.config.n_action_steps = self.steps
            self.replans += 1

        observation = {
            self.camera: wrist_image(frame, self.image_width, self.image_height),
            "observation.state": np.array([joints[j] for j in JOINTS], dtype=np.float32),
        }
        action = predict_action(observation, self.policy, self.device, self.preprocess, self.postprocess,
                                use_amp=False, task=self.cfg.grasp.task, robot_type="so101_follower")
        values = np.asarray(action.detach().cpu(), dtype=np.float64).reshape(-1)
        return dict(zip(JOINTS, values.tolist(), strict=True))


@dataclass
class Plan:
    approach: list[dict[str, float]]   # waypoints from the survey pose to where the gripper closes, gripper open
    lift: list[dict[str, float]]       # waypoints after closing, gripper squeezing
    squeeze: float                     # gripper command that holds the cup
    used: list[dict]                   # the blended takes: dataset, episode, cup, weight


class ScriptedGrasp:
    """Grasp by replaying demonstrations (models/grasp_table.json, made by yogurt.train.grasp_table).

    Check leaves the arm in the survey pose with the cup centred left-right, so where the cup sits up-down in
    the wrist picture says how far away it is. plan() takes the `neighbours` takes whose cup sat nearest to
    this one in the picture and averages their paths, weighting closer ones more. shoulder_pan in the table
    is relative to where each take started, so the path is replayed from wherever Check centred the cup."""

    def __init__(self, file: Path, cfg):
        self.cfg = cfg.grasp.scripted
        table = json.loads(Path(file).read_text())
        self.demos = table["demos"]
        if not self.demos:
            raise ValueError("the table holds no takes")
        # The cup positions only mean something from the survey pose the takes started from (pan aside).
        off = {j: abs(table["survey"][j] - cfg.poses.survey[j]) for j in BODY[1:]}
        worst = max(off, key=off.get)
        if off[worst] > self.cfg.survey_tolerance_deg:
            raise ValueError(f"made from a different survey pose ({worst} {off[worst]:.0f}° off): rebuild it with "
                             "`uv run python -m yogurt.train.grasp_table`")
        self.cups = np.array([d["cup"][:2] for d in self.demos])
        self.made = table.get("made", "?")

    def plan(self, cup: tuple[float, float], pan: float) -> tuple[Plan | None, float]:
        """The blended path for a cup centred at `cup` (fractions of the wrist picture) with the arm at `pan`,
        and how far the nearest take's cup was. None if no take had its cup within max_cup_distance."""
        distance = np.hypot(*(self.cups - np.asarray(cup)).T)
        nearest = [int(i) for i in np.argsort(distance)[: self.cfg.neighbours]
                   if distance[i] <= self.cfg.max_cup_distance]
        if not nearest:
            return None, float(distance.min())
        weight = 1 / (distance[nearest] + 0.01)
        weight /= weight.sum()

        def blend(part: str) -> list[dict[str, float]]:
            path = np.tensordot(weight, np.array([self.demos[i][part] for i in nearest]), axes=1)
            path[:, 0] += pan
            return [dict(zip(JOINTS, point.tolist(), strict=True)) for point in path]

        used = [{"dataset": self.demos[i]["dataset"], "episode": self.demos[i]["episode"],
                 "cup": self.demos[i]["cup"][:2], "weight": float(w)} for i, w in zip(nearest, weight, strict=True)]
        squeeze = float(weight @ np.array([self.demos[i]["squeeze"] for i in nearest]))
        return Plan(blend("approach"), blend("lift"), squeeze, used), float(distance.min())
