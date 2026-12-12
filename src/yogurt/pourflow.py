"""Pouring a steady stream: see when the liquid starts to flow, then tip the cup so it keeps flowing evenly.

Pour (pour.flow in config/robot.yaml) tips the ingredient cup quickly to just before a full cup would start to
pour, then creeps on while it watches the flow box: a rectangle of the wrist picture over the lip the cup pours
from. The wrist camera rides on the gripper, so the cup it holds, and the lip, stay put in the picture whatever
the arm does. Once tipped fast, a picture of the box is kept, and only the pixels that were cup in it (white) are
watched: the background turns with the wrist. A cup pixel counts once it changed and no longer looks like the cup
(darker than liquid_level, or coloured): coffee or chocolate at the lip does that, a shadow moving across the
turning cup only greys it. FlowWatch scores the share of the cup's pixels that did. Liquid as white as the cup
(milk) is not seen: the operator's Flowing, or max_onset_deg, stands in.

The angle the flow starts at gives how full the cup is: tipped by that angle, the liquid's surface just touches
the lip (Cup.volume_ml). From there the tilt follows the volume down at a steady rate (rate_ml_s): at each moment
the cup is tipped to where the liquid's surface would be at the lip with the volume left (Cup.tilt_for), plus
lead_deg so a little stands above the lip and it keeps flowing. If the cup pours slower than that rate, the
level stays above the lip and it pours faster; if faster, the level drops to the lip and the flow eases: the
amount follows the tilt, rate_ml_s x the recipe's seconds.

The cup is a straight-sided cylinder here (cup_radius_m, cup_height_m), tipped by the wrist_roll angle; a
tapered cup or a gripper that is not level makes these approximate, and rate_ml_s and lead_deg absorb it.
"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from . import config

TRACES = config.ROOT / "data" / "pour_flow.jsonl"   # one line per pour: the score and tilt of every frame
CROPS = config.ROOT / "data" / "pour_flow"          # flow.save_crops: the flow box of each frame, per pour


def flow_box_pixels(width: int, height: int, box) -> tuple[int, int, int, int]:
    """The flow box (pour.flow.box: centre x, y and size w, h, fractions of the picture) in pixels, kept inside
    the picture."""
    w = max(2, min(round(box["w"] * width), width))
    h = max(2, min(round(box["h"] * height), height))
    x1 = min(max(round(box["x"] * width - w / 2), 0), width - w)
    y1 = min(max(round(box["y"] * height - h / 2), 0), height - h)
    return x1, y1, x1 + w, y1 + h


class FlowWatch:
    """Has the liquid reached the lip? Compares the flow box with how it looked once tipped fast.

    score(): the share (0..1) of the box's cup pixels (white in the reference: cup_level, spread; shrunk a little,
    off the cup's edge) that differ from the reference by more than pixel_delta grey levels, after both are blurred,
    and no longer look like the cup (darkest channel under liquid_level, or coloured). A box with almost no cup in
    it (under 10%) watches all its pixels instead. flowing: the score has been at least threshold for `frames`
    frames in a row."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ref: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.last = 0.0
        self.run = 0

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        """The flow box, small (fast on the Pi) and blurred, in BGR."""
        x1, y1, x2, y2 = flow_box_pixels(frame.shape[1], frame.shape[0], self.cfg.box)
        crop = frame[y1:y2, x1:x2]
        scale = 96 / max(crop.shape[:2])
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(crop, (5, 5), 0)

    def _cup_like(self, crop: np.ndarray, level: float) -> np.ndarray:
        darkest, brightest = crop.min(axis=2), crop.max(axis=2).astype(np.int16)
        return (darkest >= level) & (brightest - darkest <= self.cfg.spread)

    def reference(self, frame: np.ndarray) -> None:
        crop = self._crop(frame)
        self.ref = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cup = cv2.erode(self._cup_like(crop, self.cfg.cup_level).astype(np.uint8), np.ones((5, 5), np.uint8))
        self.mask = cup.astype(bool) if cup.mean() >= 0.1 else np.ones_like(cup, bool)
        self.last, self.run = 0.0, 0

    def score(self, frame: np.ndarray) -> float:
        if self.ref is None:
            return 0.0
        crop = self._crop(frame)
        changed = np.abs(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) - self.ref) > self.cfg.pixel_delta
        changed &= self.mask & ~self._cup_like(crop, self.cfg.liquid_level)
        self.last = float(changed.sum() / self.mask.sum())
        self.run = self.run + 1 if self.last >= self.cfg.threshold else 0
        return self.last

    @property
    def flowing(self) -> bool:
        return self.run >= self.cfg.frames


class Cup:
    """A straight-sided cup of radius r and height H (metres), tipped by an angle (degrees from upright). Its
    pouring lip is the rim's lowest point once tipped."""

    def __init__(self, radius_m: float, height_m: float):
        self.r, self.h = radius_m, height_m
        self._x = np.linspace(-radius_m, radius_m, 401)
        self._chord = 2 * np.sqrt(np.maximum(radius_m ** 2 - self._x ** 2, 0.0))   # the cup's width at each x
        self._dx = self._x[1] - self._x[0]

    def volume_ml(self, tilt_deg: float) -> float:
        """What the cup holds when, tipped by tilt_deg, its liquid's surface just reaches the lip. In the cup's
        own frame that surface is a plane through the lip (x = r, at the rim) sloping down by tan(tilt) across the
        cup; the liquid is what lies under it (clipped to the bottom once it shows)."""
        slope = math.tan(math.radians(min(max(tilt_deg, 0.0), 89.9)))
        depth = np.clip(self.h - (self.r - self._x) * slope, 0.0, self.h)
        return float(np.sum(self._chord * depth) * self._dx * 1e6)

    def tilt_for(self, volume_ml: float) -> float:
        """The tilt at which a cup holding volume_ml starts to pour (the inverse of volume_ml; it falls as the
        tilt grows). 0 for a cup filled to the brim, 89.9 for an empty one."""
        if volume_ml >= self.volume_ml(0.0):
            return 0.0
        low, high = 0.0, 89.9
        for _ in range(40):
            mid = (low + high) / 2
            if self.volume_ml(mid) > volume_ml:
                low = mid
            else:
                high = mid
        return (low + high) / 2


class Trace:
    """Every frame of one pour (time, tilt, score, phase) and how it went, appended to data/pour_flow.jsonl so the
    flow box's threshold can be set from real pours. The operator's Flowing button marks when they saw it start."""

    def __init__(self, what: str, level: str, save_crops: bool):
        self.start = time.monotonic()
        self.info: dict = {"t": round(time.time()), "ingredient": what, "level": level}
        self.rows: list[list] = []
        self.folder: Path | None = None
        if save_crops:
            self.folder = CROPS / time.strftime("%Y%m%d_%H%M%S") / what
            self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, tilt: float, score: float, phase: str, frame: np.ndarray | None = None, box=None) -> None:
        self.rows.append([round(time.monotonic() - self.start, 3), round(tilt, 1), round(score, 4), phase])
        if self.folder is not None and frame is not None:
            x1, y1, x2, y2 = flow_box_pixels(frame.shape[1], frame.shape[0], box)
            cv2.imwrite(str(self.folder / f"{len(self.rows):04d}_{tilt:05.1f}.jpg"), frame[y1:y2, x1:x2])

    def mark(self, key: str, value) -> None:
        self.info[key] = value

    def save(self) -> None:
        TRACES.parent.mkdir(parents=True, exist_ok=True)
        with TRACES.open("a") as f:
            f.write(json.dumps({**self.info, "frames": self.rows}) + "\n")
