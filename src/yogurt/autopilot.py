"""Autopilot: grasp, check, put the cube down somewhere else, repeat, unattended; every grasp attempt recorded.

The cycle is the normal pipeline minus the person: Idle -> Check -> Grasp -> Verify -> Place (instead of Hand-off)
-> Return -> Idle. It runs `attempts` grasp attempts and pauses itself (back in Idle, arm home) when:
  - that many attempts are done,
  - grasps failed `max_fails_in_row` times in a row, or Check gave up (the cube is out of sight or reach),
  - a servo is hot (it waits in Idle until they cool, then goes on by itself),
  - the disk is nearly full (recordings go to data/autopilot until something copies them off).

Each attempt is saved to data/autopilot/<policy>/<time>/ as the policy saw it, one row per control step:
  wrist.avi    the wrist picture at the policy's size (640x360), Motion-JPEG
  survey.jpg   the attempt's first wrist frame (a two-camera policy's survey picture)
  state.npy    joint positions, (steps, 6), JOINTS order (observation.state)
  action.npy   joint targets sent, (steps, 6) (action)
  meta.json    policy, timing, whether the held rule fired, Verify's P(held), success
"""

import json
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .arm import JOINTS
from .grasp import wrist_image


@dataclass
class Autopilot:
    enabled: bool = False
    attempts: int = 0               # attempts to run before pausing
    done: int = 0                   # attempts so far (this run)
    successes: int = 0
    fails_in_row: int = 0
    max_fails_in_row: int = 5
    pan_min: float = -75.0          # Check sweeps only here (the table, inside the boxes)
    pan_max: float = 10.0
    roll_jitter_deg: float = 10.0   # Place turns the cube by up to this much before letting go (the scripted
                                    # grasp does not turn the wrist: a cube turned ~30 deg slips out of its jaws)
    max_temp_c: int = 50            # pause above this; resume once all servos are below cool_c
    cool_c: int = 45
    min_free_mb: int = 300
    paused: str = ""                # why it stopped by itself ("" while running)
    history: list = field(default_factory=list)   # recent attempts: {time, policy, success, p, held_rule, seconds}

    def status(self) -> dict:
        out = asdict(self)
        out["history"] = self.history[-20:]
        return out

    def pause(self, why: str) -> None:
        self.enabled, self.paused = False, why


def free_mb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e6


def place_roll(roll: float, jitter: float, limits: tuple[float, float]) -> float:
    """A wrist roll a random amount (up to jitter degrees) from roll, inside the joint's limits."""
    return min(max(roll + random.uniform(-jitter, jitter), limits[0] + 5), limits[1] - 5)


class AttemptRecorder:
    """One grasp attempt, recorded like a demonstration (see the module docstring)."""

    def __init__(self, root: Path, policy: str, fps: int, width: int = 640, height: int = 360):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = root / policy.replace("/", "_") / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps
        self.meta = {"policy": policy, "started": stamp, "fps": fps, "joints": JOINTS}
        self.writer = cv2.VideoWriter(str(self.dir / "wrist.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps,
                                      (width, height))
        self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 90)
        self.states, self.actions, self.started = [], [], time.monotonic()
        self.closed = False

    def picture(self, frame: np.ndarray) -> np.ndarray:
        """The camera frame (BGR) as the policy sees it, kept in BGR for the video file."""
        return cv2.cvtColor(wrist_image(frame, self.width, self.height), cv2.COLOR_RGB2BGR)

    def survey(self, frame: np.ndarray) -> None:
        cv2.imwrite(str(self.dir / "survey.jpg"), self.picture(frame), [cv2.IMWRITE_JPEG_QUALITY, 95])

    def add(self, frame: np.ndarray, pos: dict, target: dict) -> None:
        if self.closed:
            return
        self.writer.write(self.picture(frame))
        self.states.append([pos[j] for j in JOINTS])
        self.actions.append([target[j] for j in JOINTS])

    def close(self) -> None:
        """Finish the video and the arrays (end of Grasp). The outcome comes later, with finish()."""
        if self.closed:
            return
        self.closed = True
        self.writer.release()
        np.save(self.dir / "state.npy", np.asarray(self.states, np.float32).reshape(-1, len(JOINTS)))
        np.save(self.dir / "action.npy", np.asarray(self.actions, np.float32).reshape(-1, len(JOINTS)))
        self.meta.update(steps=len(self.states), seconds=round(time.monotonic() - self.started, 1))

    def finish(self, **outcome) -> None:
        """Write meta.json with the outcome (success, p_held, ...). Written last: a copier takes only attempts that
        have it."""
        self.close()
        self.meta.update(outcome)
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1))
        tmp.rename(self.dir / "meta.json")
