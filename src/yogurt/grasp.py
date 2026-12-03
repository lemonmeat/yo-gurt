"""The grasp, one of two ways (grasp.mode in config/robot.yaml):

act       GraspPolicy: an ACT policy trained with LeRobot on leader-arm demonstrations. Input is exactly what
          the demonstrations recorded (the wrist picture and the six joint positions); output is the next joint
          target. The camera name and picture size come from the trained policy, so a policy trained on a
          dataset recorded outside the Lab (e.g. with `lerobot-record`, camera "Wrist" at 640x480) runs too.
scripted  servo_step(): no learned model. Look at the wrist camera, make one small move that brings the cube
          towards where it sits between the jaws when they close, look again (Brain._scripted_grasp).

The arm's own safety limits apply to whatever either of them sends.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import kinematics
from .arm import JOINTS

SURVEY = "observation.images.survey"   # a two-camera policy's second camera: the attempt's first wrist frame


@dataclass
class Look:
    """Where the cube is in the wrist picture: its box's centre and height, as fractions of the picture."""
    x: float
    y: float
    size: float


@dataclass
class Start:
    """The first look of an approach, and where the gripper was then (kinematics.plane)."""
    look: Look
    height: float
    pitch: float


def progress(look: Look, start: Start, target) -> float:
    """How far the cube has grown from its size at the start to its size between the jaws: 0..1."""
    if target.size <= start.look.size:
        return 1.0
    return min(max((look.size - start.look.size) / (target.size - start.look.size), 0.0), 1.0)


def servo_step(joints: dict[str, float], look: Look, start: Start, s, pan_sign: int, hfov_deg: float
               ) -> tuple[dict[str, float] | None, str]:
    """One step of the scripted approach: the next arm pose, or None when the cube sits between the jaws.

    The target (grasp.script.target) is where the cube sits in the wrist picture when the jaws are around it,
    with the gripper pointing about pitch_deg down (as in the demonstrations it was measured on). Like a person
    reaching for it, the arm closes in along the line it sees the cube along, and as the cube grows in the
    picture (from its size at the start to its target size) two things move with it, in step:
      the spot the cube should sit at  from where it was at the start down to the target
      the gripper's angle              from where it was at the start to pitch_deg
    Each step:
      cube left/right of its spot -> turn the base towards it
      cube above/below its spot   -> slide the gripper across its pointing direction towards it
      cube smaller than target    -> advance along the camera's line of sight to the cube (bigger -> back off),
                                     only while the cube is near its spot, so it never leaves the view
    The jaw tips stay between min_height_m and the height they started at; every move is capped at max_step_m
    and max_tip_deg, both halved once the cube is fine_after of the way to its grasp size. Out of reach at that
    angle, the gripper leans flatter (up to 40°); raises ValueError if even that cannot get there."""
    target, first = s.target, start.look
    off = (abs(look.x - target.x), abs(look.y - target.y), abs(look.size - target.size))
    if max(off) <= s.tolerance:
        return None, "the cube sits between the jaws"
    grown = progress(look, start, target)
    fine = 0.5 if grown >= s.fine_after else 1.0                   # near the cube: smaller, more careful steps
    spot_x, spot_y = first.x + (target.x - first.x) * grown, first.y + (target.y - first.y) * grown
    dx, dy, dsize = look.x - spot_x, look.y - spot_y, look.size - target.size
    reach, height, pitch = kinematics.plane(joints)
    seen = np.radians(pitch + (look.y - 0.5) * hfov_deg * 9 / 16)    # line of sight to the cube (16:9 picture)
    down = np.radians(pitch)
    sight, across = np.array([np.cos(seen), -np.sin(seen)]), np.array([np.sin(down), np.cos(down)])
    slide = -s.slide_gain * dy                                     # dy < 0: cube above its spot -> slide "up"
    advance = s.advance_gain * -dsize / target.size if max(abs(dx), abs(dy)) <= s.advance_within else 0.0
    move = slide * across + advance * sight
    move *= min(1.0, s.max_step_m * fine / max(np.hypot(*move), 1e-9))
    reach, height = reach + move[0], min(max(s.min_height_m, height + move[1]), start.height)
    tip = start.pitch + (s.pitch_deg - start.pitch) * grown - pitch
    pitch += min(max(tip, -s.max_tip_deg * fine), s.max_tip_deg * fine)
    # Too far out to point that steeply down: lean the gripper flatter, as a person reaching far does.
    for flatter in range(0, 41, 5):
        if (pose := kinematics.solve(joints, reach, height, pitch - flatter)) is not None:
            pitch -= flatter
            break
    else:
        raise ValueError(f"the arm cannot reach {reach * 100:.0f} cm out at {height * 100:.0f} cm high")
    pose["shoulder_pan"] = joints["shoulder_pan"] + pan_sign * dx * hfov_deg * s.pan_gain
    why = (f"cube {grown * 100:.0f}% of the way to its grasp size, {abs(dx) * 100:.0f}% {'right' if dx > 0 else 'left'}"
           f" and {abs(dy) * 100:.0f}% {'below' if dy > 0 else 'above'} where it should be: gripper to "
           f"{reach * 100:.0f} cm out, {height * 100:.0f} cm up, {pitch:.0f}° down")
    return pose, why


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
        self.survey_camera = None   # set below; reset() here only clears the action queue
        self.reset()
        self.policy.to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=str(folder),
            preprocessor_overrides={"device_processor": {"device": self.device.type}},
        )
        # One camera (the live wrist picture), or two: the wrist plus SURVEY, the wrist frame the attempt started
        # with (survey pose, cube centred by Check), held fixed for the whole attempt (yogurt-train's
        # make_survey_dataset.py builds such datasets).
        cameras = dict(self.policy.config.image_features)
        self.survey_camera = SURVEY if SURVEY in cameras else None
        if self.survey_camera:
            cameras.pop(SURVEY)
        if len(cameras) != 1:
            raise ValueError(f"the grasp policy must take the wrist camera (and optionally {SURVEY}), not "
                             f"{list(self.policy.config.image_features) or 'none'}")
        (self.camera, feature), = cameras.items()   # e.g. "observation.images.wrist"
        _, self.image_height, self.image_width = feature.shape   # channels first
        self.survey = None

    def reset(self, survey: np.ndarray | None = None) -> None:
        """Call before each grasp attempt: forget the previous attempt's planned actions and restart the
        step schedule. survey: the wrist frame (BGR) the attempt starts with; a two-camera policy needs it."""
        # LeRobot sizes the action queue from n_action_steps on reset: size it for the largest step count.
        self.policy.config.n_action_steps = max(self.schedule)
        self.policy.reset()
        self.replans = 0      # chunks predicted so far in this attempt
        self.steps = self.schedule[0]   # steps run from the current chunk
        if self.survey_camera:
            if survey is None:
                raise ValueError("this grasp policy also takes the survey picture: pass reset() the first frame")
            self.survey = wrist_image(survey, self.image_width, self.image_height)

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
        if self.survey_camera:
            observation[self.survey_camera] = self.survey
        action = predict_action(observation, self.policy, self.device, self.preprocess, self.postprocess,
                                use_amp=False, task=self.cfg.grasp.task, robot_type="so101_follower")
        values = np.asarray(action.detach().cpu(), dtype=np.float64).reshape(-1)
        return dict(zip(JOINTS, values.tolist(), strict=True))
