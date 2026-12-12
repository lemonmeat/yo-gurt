"""The grasp, one of two ways (grasp.mode in config/robot.yaml):

act           GraspPolicy: an ACT policy trained with LeRobot on leader-arm demonstrations. Input is exactly what
              the demonstrations recorded (the wrist picture and the six joint positions); output is the next joint
              target. The camera name and picture size come from the trained policy, so a policy trained on a
              dataset recorded outside the Lab (e.g. with `lerobot-record`, camera "Wrist" at 640x480) runs too.
scripted-cup  no model: straight in towards the cup at one height and one gripper angle, until the picture is
              white (white_fraction), then close and lift (grasp.cup, Brain._cup_grasp).

The arm's own safety limits apply to whatever either of them sends.
"""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .arm import JOINTS

SURVEY = "observation.images.survey"   # a two-camera policy's second camera: the attempt's first wrist frame
CUBE = "observation.environment_state"  # a policy's detector inputs (CubeInputs), if it takes them

# The cube is held (HeldRule) once the gripper has opened, then stopped HELD_LO..HELD_HI % shut (a closed empty
# gripper reads ~1 %, the cube stops it at ~11 %), steady within HELD_FLAT for HELD_FRAMES control steps, while still
# commanded at least HELD_PUSH further closed. yogurt-train's make_grasp_dataset.py cuts demonstrations there.
OPEN_PCT, HELD_LO, HELD_HI, HELD_FLAT, HELD_PUSH, HELD_FRAMES = 19.0, 5.0, 17.0, 2.0, 2.0, 10


# ---- shared with yogurt-train/make_grasp_dataset.py: keep these two identical --------------------------------
class HeldRule:
    """Feed it the gripper's measured and commanded position every control step; held() is True once the cube
    is gripped: the gripper opened, then stopped HELD_LO..HELD_HI % shut, steady, while still commanded closed."""

    def __init__(self):
        self.opened = False
        self.recent: deque = deque(maxlen=HELD_FRAMES)

    def add(self, measured: float, commanded: float) -> bool:
        self.opened = self.opened or measured > OPEN_PCT
        self.recent.append((measured, commanded))
        if not self.opened or len(self.recent) < HELD_FRAMES:
            return False
        m = np.array([r[0] for r in self.recent])
        c = np.array([r[1] for r in self.recent])
        return bool(m.min() >= HELD_LO and m.max() <= HELD_HI and np.ptp(m) <= HELD_FLAT
                    and (m - c).min() >= HELD_PUSH)


class CubeInputs:
    """The detector inputs for the policy, one call per control step from the start of Grasp, in pixels of the
    policy's 640x360 wrist picture: [x1, y1, x2, y2, found, cx10, cy10, ok10, cx100, cy100, ok100]. The box is the
    top detection (zeros if none); cxN, cyN the mean centre over the last N steps it was found in (the Lab's red
    and purple dots), okN 1 if it was found at all in those N steps (else the mean is zeros)."""

    SIZE = 11

    def __init__(self):
        self.centres: deque = deque(maxlen=100)

    def add(self, box) -> np.ndarray:
        out = np.zeros(self.SIZE, np.float32)
        if box is None:
            self.centres.append(None)
        else:
            x1, y1, x2, y2 = (float(v) for v in box[:4])
            out[:5] = x1, y1, x2, y2, 1.0
            self.centres.append(((x1 + x2) / 2, (y1 + y2) / 2))
        recent = list(self.centres)
        for k, n in enumerate((10, 100)):
            seen = [c for c in recent[-n:] if c is not None]
            if seen:
                out[5 + 3 * k:8 + 3 * k] = np.mean([c[0] for c in seen]), np.mean([c[1] for c in seen]), 1.0
        return out
# -------------------------------------------------------------------------------------------------------------


def white_fraction(frame: np.ndarray, x0: float = 0.0, y0: float = 0.0, level: int = 150, spread: int = 45) -> float:
    """The share of a BGR picture's part from column x0 and row y0 (fractions of the width and height) to the
    bottom-right corner that is white: its darkest channel at least `level` and its channels within `spread` of
    each other. A cup right in front of the lens is a white wall nothing can detect."""
    h, w = frame.shape[:2]
    part = frame[int(h * y0):, int(w * x0):]
    if part.size == 0:
        return 0.0
    darkest, brightest = part.min(axis=2), part.max(axis=2).astype(np.int16)
    return float(((darkest >= level) & (brightest - darkest <= spread)).mean())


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
    def __init__(self, folder: Path, cfg, detect=None, pour: bool = False):
        """detect(bgr) -> the cube's box (x1, y1, x2, y2) in that picture, or None: needed by a policy that takes
        the detector inputs (CUBE). pour: the pour policy (models.act_pour); its takes always record the pan relative to
        where each take starts, so it sees its start as 0 even when its dataset is not on this machine."""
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
        self.uses_cube = CUBE in self.policy.config.input_features
        if self.uses_cube and detect is None:
            raise ValueError("this grasp policy takes the yogurt detector's output: the detector is not loaded")
        self.detect = detect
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
        # Pan relative to where the attempt starts (grasp.relative_pan): the policy is told it started at
        # pan_reference (grasp.pan_reference_deg, or the mean pan of its training data), and its pan commands are
        # turned back by the same angle. Turning the base turns the whole scene the wrist camera sees with it, so
        # a cube Check centred at any pan looks as it did in the demonstrations, outside their pans too.
        # A policy trained on takes recorded relative to their start (lab.RELATIVE_PAN) sees its start as 0, always.
        from . import lab
        trained = lab.trained_relative(folder)
        self.trained_relative = bool(trained) or (trained is None and pour)
        self.relative_pan = self.trained_relative or bool(cfg.grasp.get("relative_pan", False))
        reference = 0.0 if self.trained_relative else cfg.grasp.get("pan_reference_deg")
        self.pan_reference = float(reference) if reference is not None else self._trained_mean("shoulder_pan")
        if self.relative_pan and self.pan_reference is None:
            raise ValueError("grasp.relative_pan needs grasp.pan_reference_deg: this policy has no saved state stats")
        self.pan_offset = 0.0   # added to the pan the policy sees, taken off the pan it commands

    def _trained_mean(self, joint: str) -> float | None:
        """The mean of joint over the policy's training data, from its saved normalization stats (or None)."""
        for step in getattr(self.preprocess, "steps", []):
            mean = (getattr(step, "stats", None) or {}).get("observation.state", {}).get("mean")
            if mean is not None:
                return float(np.asarray(mean, dtype=np.float64).reshape(-1)[JOINTS.index(joint)])
        return None

    def reset(self, survey: np.ndarray | None = None, start_pan: float | None = None) -> None:
        """Call before each grasp attempt: forget the previous attempt's planned actions and restart the
        step schedule. survey: the wrist frame (BGR) the attempt starts with; a two-camera policy needs it.
        start_pan: the arm's pan now, which the policy sees as pan_reference (grasp.relative_pan)."""
        if start_pan is not None and getattr(self, "relative_pan", False):   # __init__ resets before setting it
            self.pan_offset = self.pan_reference - start_pan
        # LeRobot sizes the action queue from n_action_steps on reset: size it for the largest step count.
        self.policy.config.n_action_steps = max(self.schedule)
        self.policy.reset()
        self.replans = 0      # chunks predicted so far in this attempt
        self.steps = self.schedule[0]   # steps run from the current chunk
        self.cube = CubeInputs()        # detector history starts with the attempt, as in the demonstrations
        self.last_frame, self.box = None, None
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

        picture = wrist_image(frame, self.image_width, self.image_height)
        observation = {
            self.camera: picture,
            "observation.state": np.array([joints[j] + (self.pan_offset if j == "shoulder_pan" else 0.0)
                                           for j in JOINTS], dtype=np.float32),
        }
        if self.survey_camera:
            observation[self.survey_camera] = self.survey
        if self.uses_cube:
            # On the policy's own picture, so boxes are in its pixels. A step with no new camera frame (the camera
            # can run slower than the control loop) reuses the last detection; every step adds one row.
            if frame is not self.last_frame:
                self.last_frame = frame
                self.box = self.detect(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
            observation[CUBE] = self.cube.add(self.box)
        action = predict_action(observation, self.policy, self.device, self.preprocess, self.postprocess,
                                use_amp=False, task=self.cfg.grasp.task, robot_type="so101_follower")
        values = np.asarray(action.detach().cpu(), dtype=np.float64).reshape(-1)
        targets = dict(zip(JOINTS, values.tolist(), strict=True))
        targets["shoulder_pan"] -= self.pan_offset
        return targets
