"""The grasp, one of three ways (grasp.mode in config/robot.yaml):

act       GraspPolicy: an ACT policy trained with LeRobot on leader-arm demonstrations. Input is exactly what
          the demonstrations recorded (the wrist picture and the six joint positions); output is the next joint
          target. The camera name and picture size come from the trained policy, so a policy trained on a
          dataset recorded outside the Lab (e.g. with `lerobot-record`, camera "Wrist" at 640x480) runs too.
scripted  servo_step(): no learned model. Look at the wrist camera, make one small move that brings the cube
          towards where it sits between the jaws when they close, look again (Brain._scripted_grasp).
hybrid    both, one after the other: servo_step() brings the gripper close to the cube wherever it stands, then
          the ACT policy takes over for the last part, which looks alike for every cube position (grasp.hybrid).

The arm's own safety limits apply to whatever either of them sends.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import kinematics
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


def servo_step(joints: dict[str, float], look: Look, start: Start, s, pan_sign: int, hfov_deg: float,
               pitch_deg: float | None = None, pitch_by: float = 1.0) -> tuple[dict[str, float] | None, str]:
    """One step of the scripted approach: the next arm pose, or None when the cube sits between the jaws.

    The target (grasp.script.target) is where the cube sits in the wrist picture when the jaws are around it,
    with the gripper pointing about pitch_deg down (as in the demonstrations it was measured on). Like a person
    reaching for it, the arm closes in along the line it sees the cube along, and as the cube grows in the
    picture (from its size at the start to its target size) two things move with it, in step:
      the spot the cube should sit at  from where it was at the start down to the target
      the gripper's angle              from where it was at the start to pitch_deg (grasp.script.pitch_deg unless
                                       given), reached once the cube has grown pitch_by of the way (default: at
                                       the end; the hybrid grasp tilts sooner, to come down on the cube as the
                                       demonstrations do)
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
    final = s.pitch_deg if pitch_deg is None else pitch_deg
    tip = start.pitch + (final - start.pitch) * min(1.0, grown / pitch_by) - pitch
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


def step_schedule(steps, chunk: int, name: str) -> list[int]:
    """A step count or list of them (grasp.n_action_steps) as a list, each checked against the policy's chunk."""
    schedule = [int(s) for s in (steps if isinstance(steps, list) else [steps])]
    if not schedule or not all(1 <= s <= chunk for s in schedule):
        raise ValueError(f"{name} is {steps}: each value must be between 1 and the policy's chunk_size {chunk}")
    return schedule


class GraspPolicy:
    def __init__(self, folder: Path, cfg, detect=None):
        """detect(bgr) -> the cube's box (x1, y1, x2, y2) in that picture, or None: needed by a policy that takes
        the detector inputs (CUBE)."""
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
        self.chunk = self.policy.config.chunk_size
        self.default_schedule = self.schedule = step_schedule(cfg.grasp.n_action_steps, self.chunk,
                                                              "grasp.n_action_steps")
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

    def reset(self, survey: np.ndarray | None = None, steps=None) -> None:
        """Call before each grasp attempt: forget the previous attempt's planned actions and restart the
        step schedule. survey: the wrist frame (BGR) the attempt starts with; a two-camera policy needs it.
        steps: a step schedule for this attempt instead of grasp.n_action_steps (grasp.hybrid.n_action_steps)."""
        self.schedule = (self.default_schedule if steps is None
                         else step_schedule(steps, self.chunk, "grasp.hybrid.n_action_steps"))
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

    def note_cube(self, box, frame_shape) -> None:
        """One control step's detection made elsewhere (the hybrid grasp's scripted approach), added to the detector
        history (CUBE) as act() would add its own: box (x1, y1, x2, y2) in pixels of a frame of frame_shape, or None.
        So a policy that takes over halfway has the history of the whole attempt, as in its demonstrations."""
        if box is not None:   # into the policy's picture: wrist_image's centre crop, then its resize
            h, w = frame_shape[:2]
            keep_w = min(w, h * self.image_width / self.image_height)
            keep_h = min(h, w * self.image_height / self.image_width)
            dx, dy, scale = (w - keep_w) / 2, (h - keep_h) / 2, self.image_width / keep_w
            x1, y1, x2, y2 = ((v - d) * scale for v, d in zip(box[:4], (dx, dy, dx, dy), strict=True))
            box = tuple(min(max(v, 0.0), limit) for v, limit in
                        zip((x1, y1, x2, y2), (self.image_width, self.image_height) * 2, strict=True))
        self.cube.add(box)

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
            "observation.state": np.array([joints[j] for j in JOINTS], dtype=np.float32),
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
        return dict(zip(JOINTS, values.tolist(), strict=True))
