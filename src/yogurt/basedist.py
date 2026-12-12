"""How far out the target cup stands, seen by the base camera.

The base camera sits on the pan joint, low, about level with the cups' rims: it turns with shoulder_pan and sees
the cups' upper halves, their feet cut off by the bottom of the picture. The cups are identical, so how wide a cup
looks says how far away it is:

    reach = offset_m + size_m / width

width being the box's width as a fraction of the picture's. The box is as wide as the rim (the cups taper, the
rim is their widest part, and it is always in view). size_m is the rim's diameter over the lens's spread, offset_m
the camera's place relative to the pan axis. The rim's row says little: the camera looks at the rims edge-on, so
near and far rims sit at about the same height in the picture.

Only a cup near the picture's centre column is measured (cups.base_distance.band_deg): Carry turns the arm to the
target cup, so the base camera looks straight at it, where its lens bends least. A box touching the picture's left
or right edge is cut off: not measured.

"Reach" is the distance kinematics.plane gives: from the base's pan axis to the point between the jaw tips. A
cup's reach is to its centre (where the jaws close round it).

Calibrate: stand a cup straight in front of the arm (the arm pointing at it) at a distance measured from the pan
axis to the cup's centre, and POST /api/base_distance {"reach_m": 0.25}; repeat at 4-6 distances across the
table. Each one is a line of data/base_distance.jsonl. Then `uv run python -m yogurt.basedist` fits the two
numbers and prints them for config/robot.yaml.
"""

import json
import math
import sys
import time

import numpy as np

from . import config, vision

PAIRS = config.ROOT / "data" / "base_distance.jsonl"


def width_frac(box, width: int, margin: int = 3) -> float | None:
    """The box's width as a fraction of the picture's, or None when the box touches a side edge."""
    x1, _, x2, _ = box
    if x1 <= margin or x2 >= width - 1 - margin or x2 <= x1:
        return None
    return (x2 - x1) / width


def pick(found: list, width: int, height: int, bearing: float, cfg, hfov_deg: float):
    """The detection that is the cup standing at `bearing` (degrees in the base picture): within band_deg of it and
    not cut off at a side; of those, the ones standing on the table (reaching about as low in the picture as the
    lowest: their feet are below it), not one held up in the air over them; of those, the nearest the bearing.
    None if none fits."""
    near = []
    for d in found:
        x1, _, x2, _ = d.box
        off = abs(vision.bearing_deg((x1 + x2) / 2, width, hfov_deg) - bearing)
        if off <= cfg.band_deg and width_frac(d.box, width) is not None:
            near.append((off, d))
    if not near:
        return None
    lowest = max(d.box[3] for _, d in near)
    return min(((off, d) for off, d in near if d.box[3] >= lowest - 0.05 * height), key=lambda od: od[0])[1]


def reach(frac: float | None, cfg) -> float | None:
    """Metres out from the pan axis, from the box's width (fraction of the picture's width)."""
    if not frac:
        return None
    return float(cfg.offset_m + cfg.size_m / frac)


def angle(bearing: float, reach_m: float, cfg, hfov_deg: float) -> float:
    """Where a cup seen at `bearing` (degrees right of the picture's centre, as vision.bearing_deg works it out with
    the configured lens angle hfov_deg) and reach_m out from the pan axis stands: degrees right of where the arm
    points. The calibration says where the camera really is and how wide its lens really is: reach = offset_m +
    size_m / width is a pinhole camera offset_m ahead of the pan axis, through which a rim_m wide rim is size_m / d
    of the picture wide d away, so its half-angle has tan = rim_m / (2 size_m): about 31° for a 9 cm rim, not
    hfov_deg's 40°. A cup at angle a, reach_m out, seen from offset_m along the arm: reach_m sin(a - b) =
    -offset_m sin(b), b its true bearing. (Two pictures of one cup from pans 10° apart agree to 0.3° this way,
    2026-12-12; taking the bearing as the angle, they were 6° apart.)"""
    scale = cfg.rim_m / (2 * cfg.size_m) / math.tan(math.radians(hfov_deg) / 2)
    b = math.atan(math.tan(math.radians(bearing)) * scale)
    return math.degrees(b - math.asin(max(-1.0, min(1.0, cfg.offset_m * math.sin(b) / reach_m))))


def record(frac: float, reach_m: float, pan: float) -> None:
    PAIRS.parent.mkdir(parents=True, exist_ok=True)
    with PAIRS.open("a") as f:
        f.write(json.dumps({"t": round(time.time()), "width": round(frac, 4), "reach_m": round(reach_m, 4),
                            "pan": round(pan, 1)}) + "\n")


def fit(pairs: list[dict]) -> tuple[float, float, float, list[float]]:
    """Least squares reach = offset + size / width: (offset_m, size_m, rms error in metres, each pair's error)."""
    x = np.array([1 / p["width"] for p in pairs])
    y = np.array([p["reach_m"] for p in pairs])
    a = np.stack([np.ones_like(x), x], axis=1)
    (offset, size), *_ = np.linalg.lstsq(a, y, rcond=None)
    errors = a @ np.array([offset, size]) - y
    return float(offset), float(size), float(np.sqrt(np.mean(errors ** 2))), [float(e) for e in errors]


def main() -> int:
    pairs = [json.loads(line) for line in PAIRS.read_text().splitlines() if line.strip()] if PAIRS.exists() else []
    pairs = [p for p in pairs if "width" in p]
    if len(pairs) < 3:
        print(f"{len(pairs)} cups measured in {PAIRS}: need at least 3, at different distances")
        return 1
    reaches = [p["reach_m"] for p in pairs]
    if max(reaches) - min(reaches) < 0.08:
        print(f"the {len(pairs)} cups were all within 8 cm of each other: measure some nearer and some further out")
        return 1
    offset, size, rms, errors = fit(pairs)
    for p, e in sorted(zip(pairs, errors, strict=True), key=lambda pe: pe[0]["reach_m"]):
        print(f"  {p['reach_m'] * 100:5.1f} cm  width {p['width']:.3f}  fit off by {e * 100:+.1f} cm")
    print(f"{len(pairs)} cups between {min(reaches) * 100:.0f} and {max(reaches) * 100:.0f} cm; the fit is off by "
          f"{rms * 100:.1f} cm on average.\nPut this in config/robot.yaml:\n"
          f"cups:\n  base_distance:\n    calibrated: true\n    offset_m: {offset:.4f}\n    size_m: {size:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
