"""Configuration: config/robot.yaml (shared) + config/hardware_<machine>.yaml + config/poses.yaml."""

import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("YOGURT_ROOT", Path(__file__).resolve().parents[2]))
POSES_FILE = ROOT / "config" / "poses.yaml"
CALIBRATION_FILE = ROOT / "config" / "calibration.yaml"
POSES_HEADER = (
    "# Taught arm poses, in LeRobot degrees (gripper: 0 closed .. 100 open).\n"
    "# Re-teach any of them from the Arm panel of the UI; that rewrites this file.\n"
    "# handoff: its gripper value is ignored (the gripper keeps holding the cup).\n"
)


class Cfg(dict):
    """A dict whose keys can also be read as attributes: cfg.arm.port."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"missing config key '{key}'") from None


def _wrap(value):
    if isinstance(value, dict):
        return Cfg({k: _wrap(v) for k, v in value.items()})
    return value


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load(machine: str, extra: list[str] | tuple[str, ...] = ()) -> Cfg:
    """machine is the suffix of a config/hardware_<machine>.yaml file, e.g. 'laptop' or 'pi'. extra: more YAML
    files (paths from the repository root) merged on top, in order, e.g. config/act_survey.yaml: an experiment's
    settings without touching robot.yaml or the hardware file."""
    hardware = ROOT / "config" / f"hardware_{machine}.yaml"
    if not hardware.exists():
        known = sorted(p.stem.removeprefix("hardware_") for p in hardware.parent.glob("hardware_*.yaml"))
        raise SystemExit(f"No {hardware}. Known machines: {', '.join(known)}")
    cfg = yaml.safe_load((ROOT / "config" / "robot.yaml").read_text())
    _merge(cfg, yaml.safe_load(hardware.read_text()))
    if CALIBRATION_FILE.exists():   # what the Lab's Calibration tab fitted: over robot.yaml, under the overlays
        _merge(cfg, yaml.safe_load(CALIBRATION_FILE.read_text()) or {})
    for overlay in extra:
        file = path(overlay)
        if not file.exists():
            raise SystemExit(f"No config file {file}")
        _merge(cfg, yaml.safe_load(file.read_text()) or {})
    cfg["machine"] = machine
    cfg["poses"] = poses = yaml.safe_load(POSES_FILE.read_text())
    start = ((cfg.get("grasp") or {}).get("cup") or {}).get("start")
    if "grasp" not in poses and start and "survey" in poses:
        # Not taught yet (Teach / test in the UI): the scripted cup grasp's start position, grasp.cup.start. Its pan
        # and roll are never used: the base turns from where Check centred the cup, the roll stays what it is.
        poses["grasp"] = {"shoulder_pan": poses["survey"]["shoulder_pan"], **start,
                          "wrist_roll": poses["survey"]["wrist_roll"]}
        poses["grasp"] = {j: poses["grasp"][j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                                         "wrist_roll", "gripper")}
    return _wrap(cfg)


def save_poses(poses: dict) -> None:
    plain = {name: {j: round(float(v), 1) for j, v in pose.items()} for name, pose in poses.items()}
    POSES_FILE.write_text(POSES_HEADER + yaml.safe_dump(plain, sort_keys=False))


def secret(name: str) -> str:
    """A key such as OPENROUTER_API: from the environment, else from the repository's .env (NAME=value lines,
    never committed); "" if neither has it."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        key, _, value = line.strip().removeprefix("export ").partition("=")
        if key.strip() == name:
            return value.strip().strip("\"'")
    return ""


def path(relative: str) -> Path:
    """Resolve a path from the config files against the repository root."""
    return (ROOT / relative).resolve()
