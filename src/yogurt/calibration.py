"""The base camera's distance calibration, for the Lab's Calibration tab.

The base camera says how far out the target cup stands from how wide its box is: reach = offset_m + size_m / width
(basedist.py, cups.base_distance). Pairs are measured by hand (a cup, a ruler, the Measure button) into
data/base_distance.jsonl. Applying the fit sets the running config at once and saves it in config/calibration.yaml,
which config.load merges over robot.yaml (before the overlays given with --config), so it survives a restart.
"""

import json

import yaml

from . import basedist, config

FILE = config.CALIBRATION_FILE
HEADER = "# Written by the Lab's Calibration tab: the distance numbers it fitted. Merged over robot.yaml.\n"
SPREAD_M = 0.08   # the least spread of reaches a fit needs


def read_pairs() -> list[dict]:
    """Every pair in the file, each with `i`, its line number (what delete_pair takes)."""
    lines = basedist.PAIRS.read_text().splitlines() if basedist.PAIRS.exists() else []
    pairs = []
    for i, line in enumerate(lines):
        try:
            p = json.loads(line)
        except ValueError:
            continue
        if p.get("width") and p.get("reach_m"):
            pairs.append({**p, "i": i})
    return pairs


def delete_pair(i: int) -> None:
    lines = basedist.PAIRS.read_text().splitlines() if basedist.PAIRS.exists() else []
    if not 0 <= i < len(lines):
        raise ValueError(f"no pair {i}")
    del lines[i]
    basedist.PAIRS.write_text("".join(line + "\n" for line in lines))


def fit() -> tuple[dict | None, str]:
    """The least-squares offset and size over the pairs: ({offset_m, size_m, rms_m, n}, "") or (None, why not)."""
    pairs = read_pairs()
    if len(pairs) < 3:
        return None, f"{len(pairs)} pairs: a fit needs at least 3, at different distances"
    reaches = [p["reach_m"] for p in pairs]
    if max(reaches) - min(reaches) < SPREAD_M:
        return None, (f"the pairs are all within {SPREAD_M * 100:.0f} cm of each other: "
                      "add some nearer and some further out")
    offset, size, rms, _ = basedist.fit(pairs)
    return {"offset_m": round(offset, 4), "size_m": round(size, 4), "rms_m": round(rms, 4), "n": len(pairs)}, ""


def status(cfg) -> dict:
    saved = cfg.cups.base_distance
    found, why = fit()
    return {
        "saved": {k: saved.get(k) for k in ("offset_m", "size_m", "calibrated") if k in saved},
        "pairs": [{"i": p["i"], "t": p.get("t"), "width": p["width"], "reach_m": p["reach_m"], "pan": p.get("pan"),
                   "off_m": basedist.reach(p["width"], saved) - p["reach_m"]} for p in read_pairs()],
        "fit": found, "why": why,
    }


def apply(cfg) -> dict:
    """Use the fit now and keep it in config/calibration.yaml."""
    found, why = fit()
    if found is None:
        raise ValueError(why)
    values = {"offset_m": found["offset_m"], "size_m": found["size_m"], "calibrated": True}
    cfg.cups.base_distance.update(values)
    kept = (yaml.safe_load(FILE.read_text()) or {}) if FILE.exists() else {}
    kept.setdefault("cups", {}).setdefault("base_distance", {}).update(values)
    FILE.write_text(HEADER + yaml.safe_dump(kept, sort_keys=False))
    return found
