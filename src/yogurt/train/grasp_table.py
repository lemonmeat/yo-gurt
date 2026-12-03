"""Build the scripted grasp's lookup table from the Lab's grasp demonstrations. Nothing is trained.

    uv run python -m yogurt.train.grasp_table                       # every recorded dataset
    uv run python -m yogurt.train.grasp_table grasp_1201_consistent  # only these

Reads   data/grasp_act/<dataset>/   (disabled takes are skipped, trims are respected; collections and
                                     -clean copies are skipped: they repeat takes of other datasets)
Writes  models/grasp_table.json

A take is used when it starts from the survey pose, that is when Check found and centred the cup before the
leader arm took over (the Lab's "Start each episode from the survey pose"). From each one it keeps:
- where the cup sat in the take's first wrist picture: the detector's box, as fractions of the picture;
- the path the follower arm took: waypoints from the start to the moment the gripper closed on the cup
  (the approach), and from there to the end of the take (the lift). shoulder_pan is kept relative to the
  pan the take started at, so a path can be replayed wherever Check centred the cup.

On the robot (grasp.ScriptedGrasp, grasp.mode: scripted) the cup is measured the same way after Check, and
the paths of the takes whose cup sat nearest to it in the picture are blended and replayed.

Rebuild after recording more takes, re-teaching the survey pose or changing the yogurt detector: the cup
positions are measured with the detector, from the survey pose.
"""

import argparse
import json
import time

import av
import numpy as np

from .. import config, infer, lab, vision
from ..arm import BODY, JOINTS
from ..fsm import YOGURT_LABELS

OUT = config.ROOT / "models" / "grasp_table.json"
APPROACH_POINTS = 10   # waypoints from the start of the take to the gripper closing
LIFT_POINTS = 4        # waypoints from there to the end of the take
SURVEY_TOLERANCE = 8   # a take starts from the survey pose if every joint but the pan is this close (degrees)
MIN_OPEN = 10          # the gripper must open at least this far (%) before it closes on the cup


def first_frame(video: av.container.InputContainer, at: float) -> np.ndarray | None:
    """The frame at `at` seconds into a video file (the Lab stores many takes per file), as BGR."""
    stream = video.streams.video[0]
    video.seek(int(at / stream.time_base), stream=stream, backward=True)
    for frame in video.decode(stream):
        if frame.time is not None and frame.time >= at - 0.5 / float(stream.average_rate or 30):
            return frame.to_ndarray(format="bgr24")
    return None


def closing(gripper: np.ndarray) -> tuple[int, int] | None:
    """(frame of widest opening, frame the gripper closed on the cup) in the leader's gripper trace.
    The takes start with the gripper shut or part open, open it on the way in, then close it on the cup."""
    widest = int(np.argmax(gripper))
    if gripper[widest] < MIN_OPEN:
        return None
    shut = np.nonzero(gripper[widest:] < gripper[widest] / 2)[0]
    return (widest, widest + int(shut[0])) if len(shut) else None


def take(name: str, episode: dict, kept: tuple[int, int], survey: np.ndarray, detector, cfg, videos) -> dict | str:
    """One take's table entry, or why it cannot be used."""
    trace = lab.joints(name, episode["index"])
    state, action = np.asarray(trace["state"]), np.asarray(trace["action"])
    if trace["names"] != JOINTS:
        return f"its joints are {trace['names']}"
    off = np.abs(state[0, 1:5] - survey).max()
    if off > SURVEY_TOLERANCE:
        return "did not start from the survey pose"
    start, end = kept
    found = closing(action[start:end, 5])
    if found is None:
        return "the gripper never opened and closed on the cup"
    widest, shut = start + found[0], start + found[1]
    if shut - start < APPROACH_POINTS or end - shut < LIFT_POINTS:
        return "too short around the moment the gripper closed"

    clip = episode["videos"]["wrist"]
    path = lab.video_file(name, "wrist", clip["chunk"], clip["file"])
    if path not in videos:
        videos[path] = av.open(str(path))
    picture = first_frame(videos[path], clip["from"])
    if picture is None:
        return "its first wrist picture could not be read"
    cups = detector.detect(picture, cfg.check.confidence)
    if not cups:
        return "the detector sees no cup in its first wrist picture"
    height, width = picture.shape[:2]
    x1, y1, x2, y2 = cups[0].box
    cup = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]

    # Body joints from where the follower really was (in a DART take that is the path that worked), the
    # gripper from what the leader commanded (the follower's gripper stops at the cup, the command squeezes).
    def points(frames: np.ndarray, gripper: np.ndarray) -> list[list[float]]:
        body = state[frames, :5].copy()
        body[:, 0] -= state[0, 0]   # pan relative to where the take started
        return np.round(np.column_stack([body, gripper]), 2).tolist()

    approach = np.linspace(start, shut, APPROACH_POINTS).round().astype(int)
    opening = np.where(approach >= widest, action[widest, 5], action[approach, 5])  # stays open until it arrives
    lift = np.linspace(shut, end - 1, LIFT_POINTS + 1).round().astype(int)[1:]
    squeeze = float(np.median(action[shut:end, 5]))
    return {"dataset": name, "episode": episode["index"], "cup": np.round(cup, 4).tolist(),
            "approach": points(approach, opening), "lift": points(lift, np.full(len(lift), squeeze)),
            "squeeze": round(squeeze, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help="dataset names in data/grasp_act (default: all recordings)")
    args = parser.parse_args()
    cfg = config.load("laptop")

    names = args.datasets or sorted(
        p.name for p in lab.root().iterdir()
        if (p / "meta" / "info.json").is_file() and not lab.is_collection(p) and not p.name.endswith(lab.CLEAN_SUFFIX))
    weights = config.path(cfg.models.yogurt_detector).with_suffix(".onnx")  # the CPU copy, also beside a .hef
    detector = vision.YogurtDetector(infer.load(weights), YOGURT_LABELS)
    survey = np.array([cfg.poses.survey[j] for j in BODY[1:]])

    demos, videos = [], {}
    for name in names:
        path = lab.dataset_dir(name)
        info = lab._info(path)
        episodes = {e["index"]: e for e in lab._episodes(path, info)}
        skipped: dict[str, int] = {}
        used = 0
        for index, start, end in lab._usable(path, info):
            entry = take(name, episodes[index], (start, end), survey, detector, cfg, videos)
            if isinstance(entry, str):
                skipped[entry] = skipped.get(entry, 0) + 1
            else:
                demos.append(entry)
                used += 1
        print(f"{name}: {used} take(s) used" + "".join(f"; {n} skipped: {why}" for why, n in skipped.items()))
    for video in videos.values():
        video.close()
    if not demos:
        raise SystemExit("No usable takes: record grasp demonstrations in the Lab with "
                         "'Start each episode from the survey pose' ticked.")

    cups = np.array([d["cup"][:2] for d in demos])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "made": time.strftime("%Y-%m-%d %H:%M"), "detector": weights.name,
        "survey": {j: round(float(cfg.poses.survey[j]), 1) for j in JOINTS},
        "demos": demos,
    }))
    print(f"wrote {OUT.relative_to(config.ROOT)}: {len(demos)} takes, cups between x {cups[:, 0].min():.2f}.."
          f"{cups[:, 0].max():.2f} and y {cups[:, 1].min():.2f}..{cups[:, 1].max():.2f} of the wrist picture")


if __name__ == "__main__":
    main()
