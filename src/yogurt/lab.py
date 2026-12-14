"""The Lab: grasp demonstrations as LeRobot datasets, recorded and managed the way LeLab does it.

Every dataset is a standard LeRobot v3 dataset in data/grasp_act/<name>/ (repo id local/<name>), so
`lerobot-train` reads it directly. A recording session (`Session`) writes N episodes into one dataset;
the state machine drives its phases (fsm.Brain._demonstrate). The functions below list the datasets,
read an episode back for the browser (video window and joint trace), delete episodes or datasets,
move episodes from one dataset to another and combine datasets into collections.
"""

import json
import logging
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import collect, config
from .arm import JOINTS, open_feetech
from .grasp import wrist_image

log = logging.getLogger("yogurt.lab")

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
NAME_RULE = "1-64 letters, digits, '.', '_' or '-', starting with a letter or digit"
CAMERA = "observation.images."  # LeRobot's prefix for camera features
ROBOT_TYPE = "so101_follower"
LOCK = threading.Lock()  # held while a dataset is being rewritten or deleted


def root() -> Path:
    return collect.DATA / "grasp_act"


def repo_id(name: str) -> str:
    return f"local/{name}"


def check_name(name) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"a dataset name is {NAME_RULE}")
    return name


def dataset_dir(name: str) -> Path:
    path = root() / check_name(name)
    if not (path / "meta" / "info.json").is_file():
        raise LookupError(f"there is no dataset called {name}")
    return path


def _info(path: Path) -> dict:
    return json.loads((path / "meta" / "info.json").read_text())


def _cameras(info: dict) -> list[str]:
    return sorted(k.removeprefix(CAMERA) for k, f in info["features"].items()
                  if k.startswith(CAMERA) and f.get("dtype") == "video")


def _episodes(path: Path, info: dict) -> list[dict]:
    """Per-episode rows from meta/episodes, sorted by index. Raises if the index cannot be read."""
    import pyarrow.parquet as pq

    fps, cameras, rows = info["fps"], _cameras(info), []
    for file in sorted((path / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        wanted = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
        for cam in cameras:
            wanted += [f"videos/{CAMERA}{cam}/{k}" for k in ("chunk_index", "file_index", "from_timestamp",
                                                             "to_timestamp")]
        for r in pq.read_table(file, columns=wanted).to_pylist():
            rows.append({
                "index": int(r["episode_index"]), "length": int(r["length"]),
                "duration_s": round(int(r["length"]) / fps, 2), "tasks": list(r["tasks"] or []),
                "data": [int(r["data/chunk_index"]), int(r["data/file_index"])],
                "videos": {cam: {"chunk": int(r[f"videos/{CAMERA}{cam}/chunk_index"]),
                                 "file": int(r[f"videos/{CAMERA}{cam}/file_index"]),
                                 "from": float(r[f"videos/{CAMERA}{cam}/from_timestamp"]),
                                 "to": float(r[f"videos/{CAMERA}{cam}/to_timestamp"])} for cam in cameras},
            })
    rows.sort(key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(info["total_episodes"])):
        raise RuntimeError(f"its episode index lists {len(rows)} of {info['total_episodes']} episodes")
    return rows


def _problem(path: Path, info: dict) -> str | None:
    """Why LeRobot cannot use this dataset, or None if it can."""
    try:
        _episodes(path, info)
        return None
    except Exception as e:
        return (f"Unreadable: {e}. Most likely its recording was interrupted (power cut, crash) before the "
                "dataset was finalised. It cannot be repaired; delete it.")


# What a dataset demonstrates, kept beside it in <dataset>/kind.json ({"kind": "pour"}). Datasets without the file
# are grasp demonstrations (all of them were, before pouring). A kind's policy is used through its models entry.
# Since 2026-12-11 every new dataset records shoulder_pan relative to where each take starts (Session.add): the
# robot's own grasp starts with the cup centred by Check, and its pour right over the target cup, wherever those
# stand, so only the turn from there is the demonstration. kind.json says so (RELATIVE_PAN); older datasets hold the
# absolute pan, keep recording it, and are never mixed with relative ones.
KIND_FILE = "kind.json"
RELATIVE_PAN = {"shoulder_pan": "relative to the take's start"}
KINDS = {"grasp": {"model": "models.act_grasp", "what": "grasp a cup"},
         "pour": {"model": "models.act_pour", "what": "pour from a held cup into another"}}


def _kind_file(path: Path) -> dict:
    try:
        data = json.loads((path / KIND_FILE).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def kind(path: Path) -> str:
    value = _kind_file(path).get("kind")
    return value if value in KINDS else "grasp"


def relative_pan(path: Path) -> bool:
    """Whether the dataset records shoulder_pan relative to where each take started (RELATIVE_PAN)."""
    return _kind_file(path).get("shoulder_pan") == RELATIVE_PAN["shoulder_pan"]


def _write_kind(path: Path, value: str, relative: bool) -> None:
    if value != "grasp" or relative:
        (path / KIND_FILE).write_text(json.dumps({"kind": value, **(RELATIVE_PAN if relative else {})}))


def _same_kind(a: Path, b: Path, a_name: str, b_name: str) -> None:
    if kind(a) != kind(b):
        raise ValueError(f"{b_name} holds {kind(b)} demonstrations and {a_name} {kind(a)} demonstrations: "
                         "a policy learns one of them, so they are never mixed")
    if relative_pan(a) != relative_pan(b):
        rel, ab = (a_name, b_name) if relative_pan(a) else (b_name, a_name)
        raise ValueError(f"{rel} records the base pan relative to each take's start and {ab} the absolute pan: "
                         "a policy learns one of them, so they are never mixed")


def trained_relative(folder) -> bool | None:
    """Whether the policy in folder (a pretrained_model) learnt from a dataset that records the pan relative to each
    take's start: its train_config.json names the dataset. None when that dataset is not on this machine."""
    try:
        dataset = json.loads((Path(folder) / "train_config.json").read_text())["dataset"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for name in (Path(str(dataset.get("root") or "")).name, str(dataset.get("repo_id") or "").split("/")[-1]):
        if name and (root() / name / "meta" / "info.json").exists():
            return relative_pan(root() / name)
    return None


# Marks on episodes, kept in dart.json and carried along when episodes are deleted, moved or copied:
#   perturbed: takes with DART noise (see dart.py)
#   corrected: corrections (HG-DAgger): the policy drove until the operator took over with the leader arm,
#              and the take is only that takeover
DART_FILE = "dart.json"
MARKS = ("perturbed", "corrected")


def marks(path: Path) -> dict[str, set[int]]:
    try:
        raw = json.loads((path / DART_FILE).read_text())
    except (OSError, ValueError):
        raw = {}
    out = {}
    for key in MARKS:
        try:
            out[key] = {int(i) for i in raw.get(key, [])}
        except (TypeError, ValueError, AttributeError):
            out[key] = set()
    return out


def perturbed(path: Path) -> set[int]:
    return marks(path)["perturbed"]


def _write_marks(path: Path, m: dict) -> None:
    (path / DART_FILE).write_text(json.dumps({key: sorted(m.get(key, ())) for key in MARKS}))


# ---- cleaning: trims and disabled episodes ----------------------------------------------------
# Kept beside the recording in <dataset>/cleaning.json and never applied to it, so every edit can be
# undone: {"episodes": {"<index>": {"disabled": true, "trim": [first frame, end frame (exclusive)]}}}.
# lerobot-train cannot read it, so export_clean() writes a copy with the edits applied, to train on.
CLEAN_FILE = "cleaning.json"
CLEAN_SUFFIX = "-clean"


def cleaning(path: Path) -> dict[int, dict]:
    try:
        raw = json.loads((path / CLEAN_FILE).read_text())["episodes"]
        return {int(k): v for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _write_cleaning(path: Path, edits: dict[int, dict]) -> None:
    edits = {i: e for i, e in edits.items() if e.get("disabled") or e.get("trim")}
    file = path / CLEAN_FILE
    if not edits and not file.exists():
        return
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"episodes": {str(i): edits[i] for i in sorted(edits)}}, indent=1))
    tmp.replace(file)  # never a half-written file, even on a power cut


def _kept_range(edit: dict | None, length: int) -> tuple[int, int]:
    start, end = (edit or {}).get("trim") or (0, length)
    return max(0, min(int(start), length)), max(0, min(int(end), length))


def clean_name(name: str) -> str:
    return name[:64 - len(CLEAN_SUFFIX)] + CLEAN_SUFFIX


def set_cleaning(name: str, index: int, disabled=None, trim="keep") -> dict:
    """Disable/enable one episode and/or set its trim ([start, end) in frames, or None for the whole take)."""
    path = dataset_dir(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    _not_collection(name, path, "trim or disable the take in the dataset it comes from")
    episode = next((e for e in _episodes(path, info) if e["index"] == index), None)
    if episode is None:
        raise LookupError(f"{name} has no episode {index}")
    edits = cleaning(path)
    edit = dict(edits.get(index, {}))
    if disabled is not None:
        if not isinstance(disabled, bool):
            raise ValueError("disabled must be true or false")
        edit["disabled"] = disabled
    if trim != "keep":
        if trim is None:
            edit.pop("trim", None)
        else:
            if (not isinstance(trim, list) or len(trim) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in trim)):
                raise ValueError("trim must be [first frame, end frame]")
            start, end = trim
            if not 0 <= start < end <= episode["length"]:
                raise ValueError(f"trim must satisfy 0 <= start < end <= {episode['length']}")
            if end - start < info["fps"] // 2:
                raise ValueError("a trimmed episode must keep at least half a second")
            edit["trim"] = None if (start, end) == (0, episode["length"]) else [start, end]
    edits[index] = {k: v for k, v in edit.items() if v}
    _write_cleaning(path, edits)
    return edits[index]


def grasp_span(action: np.ndarray, names: list[str], fps: int) -> tuple[int, int] | None:
    """The part of a grasp take worth learning, [start, end) in frames: from just before the leader first moves to
    half a second after the arm is still again with the gripper shut on the cup (lifted and held). None when the
    take has no such moment (the gripper never opened and shut, or the arm never stood still after): left as it is.

    "Shut" is relative to how far that take opened (operators open the gripper anywhere from 20 to 90 %): the first
    frame after the widest opening that is 70 % of the way back to the take's tightest grip.

    Idle frames at the start teach the policy to stand still where it should start moving; seconds of holding after
    the lift teach it nothing it needs (the robot's Verify takes over there) and dilute the rest."""
    body = [i for i, n in enumerate(names) if n != "gripper"]
    grip, arm = action[:, names.index("gripper")], action[:, body]
    n, half = len(action), max(1, fps // 2)
    moved = np.nonzero(np.abs(arm - arm[0]).max(axis=1) > 1.0)[0]   # degrees: the leader's own jitter is well under
    start = max(0, int(moved[0]) - fps // 4) if len(moved) else 0
    widest = int(np.argmax(grip))
    tightest = float(grip[widest:].min())
    if grip[widest] - tightest < 8:   # percent: it never really opened and shut
        return None
    shut = np.nonzero(grip[widest:] <= tightest + 0.3 * (grip[widest] - tightest))[0]
    closed = widest + int(shut[0])
    # after closing: the lift, then the first half-second in which no joint moves more than 1.5° (a hand on the
    # leader never holds it stiller)
    for t in range(closed + half, n - half + 1):
        window = arm[t:t + half]
        if (window.max(axis=0) - window.min(axis=0)).max() < 1.5:
            end = t + half
            return (start, end) if end - start >= half and (start, end) != (0, n) else None
    return None


def auto_trim(name: str) -> dict:
    """Trim every grasp take of a dataset that has no trim yet to grasp_span. Pour takes end where the operator
    ended them (at the tip), so they are left alone. Like every trim it is only stored in cleaning.json."""
    path = dataset_dir(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    _not_collection(name, path, "trim the takes in the datasets it is made of")
    if kind(path) != "grasp":
        raise ValueError("only grasp takes are trimmed automatically: a pour take ends where you ended it, at the tip")
    edits, trimmed, kept, cut = cleaning(path), 0, 0, 0
    for e in _episodes(path, info):
        if (edits.get(e["index"]) or {}).get("trim"):
            kept += 1   # trimmed by hand: never overridden
            continue
        trace = joints(name, e["index"])
        span = grasp_span(np.asarray(trace["action"]), trace["names"], info["fps"])
        if span is None:
            kept += 1
            continue
        edits[e["index"]] = {**edits.get(e["index"], {}), "trim": list(span)}
        trimmed, cut = trimmed + 1, cut + e["length"] - (span[1] - span[0])
    _write_cleaning(path, edits)
    return {"trimmed": trimmed, "left": kept, "seconds_cut": round(cut / info["fps"], 1)}


def _link_or_copy(src: Path, dst: Path) -> None:
    """A hard link shares the bytes (instant, no extra disk). Deleting episodes from the source later
    writes new files and swaps folders, so a linked file is never changed under the copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def _dense(value) -> np.ndarray:
    """Parquet hands nested lists back as arrays of arrays; LeRobot wants one (e.g. 3,1,1) array."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return np.stack([_dense(v) for v in value])
    return np.asarray(value)


def _usable(path: Path, info: dict) -> list[tuple[int, int, int]]:
    """(episode, first frame, end frame) of every enabled episode of a dataset, cut to its trim."""
    edits = cleaning(path)
    return [(e["index"], *_kept_range(edits.get(e["index"]), e["length"]))
            for e in _episodes(path, info) if not edits.get(e["index"], {}).get("disabled")]


def _build(out: Path, parts: list[tuple[Path, dict, list[tuple[int, int, int]]]]) -> int:
    """Write into `out` a normal LeRobot v3 dataset made of the given episodes, in order: for each source
    folder (with its info.json), a list of (episode, first frame, end frame). Returns its frame count.

    No video is decoded or re-encoded. In a v3 dataset every episode is a time window into a shared
    video file, so the new dataset links the source video files it needs (renumbered, as two sources
    both have a file-000) and only writes new frame rows and episode windows: a trim moves the window's
    start and end. Seconds even on the Pi, and the frames are exactly the recorded ones. Joint
    statistics (used to normalise training) are recomputed from the kept frames; picture statistics
    are taken from the original episodes. Tasks are merged and renumbered; DART marks come along.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
    from lerobot.datasets.io_utils import flatten_dict, load_tasks, write_stats, write_tasks

    info = parts[0][1]
    fps, cams = info["fps"], [CAMERA + c for c in _cameras(info)]
    numeric = {k: f for k, f in info["features"].items() if f["dtype"] not in ("video", "image", "string")}
    per_chunk = info.get("chunks_size", 1000)
    tasks: dict[str, int] = {}
    videos: dict[tuple[str, Path, int, int], tuple[int, int]] = {}  # (camera, source, chunk, file): new (chunk, file)
    new_rows, new_meta, all_stats, total, schema, columns = [], [], [], 0, None, None
    out_marks = {key: set() for key in MARKS}

    for path, src_info, episodes in parts:
        if not episodes:
            continue
        task_index = {int(row["task_index"]): tasks.setdefault(task, len(tasks))
                      for task, row in load_tasks(path).iterrows()}
        episode_meta = pd.concat([pq.read_table(f).to_pandas()
                                  for f in sorted((path / "meta" / "episodes").glob("chunk-*/file-*.parquet"))])
        episode_meta = episode_meta.set_index("episode_index", drop=False)
        columns = columns or list(episode_meta.columns)
        data_files = sorted((path / "data").glob("chunk-*/file-*.parquet"))
        schema = schema or pq.read_schema(data_files[0])
        wanted = {i for i, _, _ in episodes}
        frames = pd.concat([pq.read_table(f, filters=[("episode_index", "in", sorted(wanted))]).to_pandas()
                            for f in data_files])
        by_episode = {i: f.sort_values("frame_index") for i, f in frames.groupby("episode_index")}
        src_marks = marks(path)

        for old_index, start, end in episodes:
            new_index = len(new_meta)
            part = by_episode[old_index].iloc[start:end].copy()
            n = len(part)
            part["episode_index"] = new_index
            part["frame_index"] = np.arange(n)
            part["timestamp"] = (np.arange(n) / fps).astype(np.float32)
            part["index"] = np.arange(total, total + n)
            part["task_index"] = part["task_index"].map(task_index).astype(np.int64)
            new_rows.append(part)
            for key, marked in src_marks.items():
                if old_index in marked:
                    out_marks[key].add(new_index)

            stats = compute_episode_stats(
                {k: np.stack(part[k].to_numpy()) if numeric[k]["shape"] != [1] else part[k].to_numpy()
                 for k in numeric}, numeric)
            old = episode_meta.loc[old_index]
            for cam in cams:  # picture statistics: the original episode's (close enough for normalising)
                stats[cam] = {k.split("/")[-1]: _dense(old[k])
                              for k in episode_meta.columns if k.startswith(f"stats/{cam}/")}
            all_stats.append(stats)

            meta = {"episode_index": new_index, "tasks": list(old["tasks"]), "length": n,
                    "data/chunk_index": 0, "data/file_index": 0,
                    "dataset_from_index": total, "dataset_to_index": total + n,
                    "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
            for cam in cams:
                key = (cam, path, int(old[f"videos/{cam}/chunk_index"]), int(old[f"videos/{cam}/file_index"]))
                if key not in videos:
                    videos[key] = divmod(sum(k[0] == cam for k in videos), per_chunk)
                begin = float(old[f"videos/{cam}/from_timestamp"])
                meta.update({f"videos/{cam}/chunk_index": videos[key][0], f"videos/{cam}/file_index": videos[key][1],
                             f"videos/{cam}/from_timestamp": begin + start / fps,
                             f"videos/{cam}/to_timestamp": begin + end / fps})
            meta.update({f"stats/{k}": (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in flatten_dict(stats).items()})
            new_meta.append(meta)
            total += n

    data_file = out / info["data_path"].format(chunk_index=0, file_index=0)
    data_file.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(pd.concat(new_rows), schema=schema, preserve_index=False), data_file)

    meta_file = out / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    meta_file.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(new_meta)[columns], preserve_index=False), meta_file)

    for (cam, path, chunk, file), (new_chunk, new_file) in videos.items():
        src_info = next(i for p, i, _ in parts if p == path)
        _link_or_copy(path / src_info["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file),
                      out / info["video_path"].format(video_key=cam, chunk_index=new_chunk, file_index=new_file))
    write_tasks(pd.DataFrame({"task_index": list(tasks.values())}, index=pd.Index(list(tasks), name="task")), out)
    write_stats(aggregate_stats(all_stats), out)
    (out / "meta" / "info.json").write_text(json.dumps(
        {**info, "total_episodes": len(new_meta), "total_frames": total, "total_tasks": len(tasks),
         "splits": {"train": f"0:{len(new_meta)}"}}, indent=4))
    if any(out_marks.values()):
        _write_marks(out, out_marks)
    return total


def export_clean(name: str) -> dict:
    """Write <name>-clean: the enabled episodes, each cut to its trim, as a normal LeRobot v3 dataset that
    links the original video files (see _build). Built in a staging folder and swapped in at the end, so
    an earlier copy survives a failure."""
    path = dataset_dir(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    if name.endswith(CLEAN_SUFFIX):
        raise ValueError("this is already a cleaned copy: clean the original dataset instead")
    if is_collection(path):
        raise ValueError("a collection already leaves out disabled takes and applies trims: train on it directly")
    kept = _usable(path, info)
    if not kept:
        raise ValueError("every episode is disabled: nothing to export")
    edits = cleaning(path)

    target_name = clean_name(name)
    target = root() / target_name
    staging = Path(tempfile.mkdtemp(prefix=f".{target_name}.export-", dir=root()))
    out = staging / "new"
    try:
        total = _build(out, [(path, info, kept)])
        _write_kind(out, kind(path), relative_pan(path))
        (out / "SOURCE.json").write_text(json.dumps(
            {"source": name, "episodes": [i for i, _, _ in kept],
             "trims": {str(i): edits[i]["trim"] for i, _, _ in kept if edits.get(i, {}).get("trim")}}, indent=1))
        _swap_in(staging, [(out, target)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log.info("exported %s: %d episodes, %d frames", target_name, len(kept), total)
    return {"name": target_name, "episodes": len(kept), "frames": total, "train_command": train_command(target_name)}


# ---- collections: several datasets as one, without copying them -------------------------------
# A collection is a normal LeRobot dataset in data/grasp_act/<name>/ built from other datasets by
# _build, so lerobot-train and the Hub take it as it is. Its videos are hard links to theirs (no extra
# disk space): only its frame rows and metadata take room. It uses each dataset as cleaned in the Lab
# (disabled takes left out, trims applied). collection.json names its datasets and what they looked
# like when it was built; when one of them has changed since, the Lab rebuilds the collection (in
# seconds) before showing or uploading it.
COLLECTION_FILE = "collection.json"  # {"datasets": [names], "built": {name: signature}, "episodes": [[name, episode, start, end]]}


def is_collection(path: Path) -> bool:
    return (path / COLLECTION_FILE).is_file()


def _manifest(path: Path) -> dict | None:
    try:
        raw = json.loads((path / COLLECTION_FILE).read_text())
        return {"datasets": list(raw["datasets"]), "built": dict(raw.get("built", {})),
                "episodes": list(raw.get("episodes", []))}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _signature(path: Path) -> list:
    """Changes whenever the dataset is rewritten (recorded into, episodes deleted or moved), cleaned or
    re-marked: every one of those writes a new info.json, cleaning.json or dart.json."""
    out = []
    for file in (path / "meta" / "info.json", path / CLEAN_FILE, path / DART_FILE):
        try:
            st = file.stat()
            out.append([file.name, st.st_ino, st.st_mtime_ns])
        except OSError:
            pass
    return out


def _not_collection(name: str, path: Path, instead: str) -> None:
    if is_collection(path):
        raise ValueError(f"{name} is a collection: {instead}")


def _collection_parts(name: str, datasets) -> list[tuple[Path, dict, list[tuple[int, int, int]]]]:
    """The datasets a collection is made of, checked, with the episodes it takes from each."""
    if not isinstance(datasets, list) or not datasets or not all(isinstance(d, str) for d in datasets):
        raise ValueError("choose at least one dataset for the collection")
    if len({d.lower() for d in datasets}) != len(datasets):
        raise ValueError("a dataset is listed twice")
    parts = []
    for d in datasets:
        if d.lower() == name.lower():
            raise ValueError("a collection cannot contain itself")
        path = dataset_dir(d)
        if is_collection(path):
            raise ValueError(f"{d} is a collection itself: choose the datasets in it instead")
        if d.endswith(CLEAN_SUFFIX):
            raise ValueError(f"{d} is a cleaned copy: choose {d.removesuffix(CLEAN_SUFFIX)} instead (a collection "
                             "leaves out its disabled takes and applies its trims by itself)")
        info = _info(path)
        if problem := _problem(path, info):
            raise RuntimeError(f"{d}: {problem}")
        if parts:
            _same_kind(parts[0][0], path, datasets[0], d)
        if parts and (differences := _mergeable(parts[0][1], info, d)):
            raise ValueError(f"{d} was recorded differently from {datasets[0]}, so they cannot be trained on together: "
                             + "; ".join(differences))
        parts.append((path, info, _usable(path, info)))
    if not any(episodes for _, _, episodes in parts):
        raise ValueError("every episode of these datasets is disabled: nothing to collect")
    return parts


def _write_collection(name: str, datasets: list[str]) -> dict:
    built = {d: _signature(root() / d) for d in datasets}  # before reading: a change during the build shows as stale
    parts = _collection_parts(name, datasets)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.collect-", dir=root()))
    out = staging / "new"
    try:
        total = _build(out, parts)
        _write_kind(out, kind(parts[0][0]), relative_pan(parts[0][0]))
        (out / COLLECTION_FILE).write_text(json.dumps(
            {"datasets": datasets, "built": built,
             "episodes": [[d, i, a, b] for d, (_, _, episodes) in zip(datasets, parts) for i, a, b in episodes]},
            indent=1))
        _swap_in(staging, [(out, root() / name)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    episodes = sum(len(e) for _, _, e in parts)
    log.info("built collection %s from %s: %d episodes, %d frames", name, datasets, episodes, total)
    return {"name": name, "episodes": episodes, "frames": total, "train_command": train_command(name)}


def save_collection(name: str, datasets, new: bool) -> dict:
    """Create a collection of these datasets, or (new=False) change which datasets an existing one holds."""
    check_name(name)
    if not isinstance(new, bool):
        raise ValueError("new must be true or false")
    if new:
        if name.endswith(CLEAN_SUFFIX):
            raise ValueError(f"names ending in {CLEAN_SUFFIX} are for cleaned copies")
        if root().is_dir() and any(p.name.lower() == name.lower() for p in root().iterdir()):
            raise ValueError(f"a dataset called {name} already exists: choose another name")
        root().mkdir(parents=True, exist_ok=True)
    elif not is_collection(dataset_dir(name)):
        raise ValueError(f"{name} is not a collection")
    return _write_collection(name, datasets)


def collection_status(name: str) -> dict | None:
    """None for a dataset that is not a collection. `stale`: one of its datasets changed since it was built;
    `missing`: datasets it names that no longer exist (deleted, or emptied by moving their episodes out)."""
    manifest = _manifest(root() / name)
    if manifest is None:
        return None
    missing = [d for d in manifest["datasets"] if not (root() / d / "meta" / "info.json").is_file()]
    stale = any(_signature(root() / d) != manifest["built"].get(d) for d in manifest["datasets"] if d not in missing)
    return {"datasets": manifest["datasets"], "missing": missing, "stale": stale}


def refresh_collection(name: str) -> bool:
    """Rebuild a collection whose datasets changed since it was built. Returns whether it was rebuilt."""
    status = collection_status(name)
    if status is None or not (status["stale"] or status["missing"]):
        return False
    if status["missing"]:
        gone = status["missing"]
        raise ValueError(f"{', '.join(gone)} {'no longer exists' if len(gone) == 1 else 'no longer exist'}: "
                         f"edit the collection to leave {'it' if len(gone) == 1 else 'them'} out")
    _write_collection(name, status["datasets"])
    return True


# ---- Hugging Face Hub -------------------------------------------------------------------------
# The token is kept where huggingface_hub always keeps it (~/.cache/huggingface/token on the robot
# computer, or HF_TOKEN), so `hf auth login` in a terminal and the Lab's form share one login.
HUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")


def hub_status() -> dict:
    import huggingface_hub as hub

    if not hub.get_token():
        return {"logged_in": False, "user": None}
    try:
        return {"logged_in": True, "user": hub.whoami()["name"]}
    except Exception:
        return {"logged_in": False, "user": None, "problem": "the saved Hugging Face token was refused or the Hub "
                                                             "could not be reached"}


def hub_login(token) -> dict:
    import huggingface_hub as hub

    if not isinstance(token, str) or not token.strip().startswith("hf_"):
        raise ValueError("paste a Hugging Face access token (it starts with hf_) with write permission")
    token = token.strip()
    try:
        user = hub.whoami(token=token)["name"]
    except Exception:
        raise ValueError("Hugging Face did not accept that token") from None  # never echo the token
    hub.login(token=token, add_to_git_credential=False, skip_if_logged_in=False)
    log.info("logged in to Hugging Face as %s", user)
    return {"logged_in": True, "user": user}


def upload(name: str, repo: str, private: bool) -> dict:
    """Push one dataset (an original, a -clean copy or a collection) to the Hub as a LeRobot dataset. A
    collection is brought up to date first; its linked videos upload as ordinary files."""
    from lerobot.datasets import LeRobotDataset

    path = dataset_dir(name)
    refresh_collection(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    if not isinstance(repo, str) or not HUB_REPO.fullmatch(repo):
        raise ValueError("the Hub repository is <user or organisation>/<name>, e.g. alice/yogurt-grasp")
    if not isinstance(private, bool):
        raise ValueError("private must be true or false")
    if not hub_status()["logged_in"]:
        raise RuntimeError("log in to Hugging Face first")
    dataset = LeRobotDataset(repo, root=path)
    dataset.push_to_hub(private=private, tags=["yo-gurt", "so101", "LeRobot"], upload_large_folder=False)
    log.info("uploaded %s to https://huggingface.co/datasets/%s", name, repo)
    return {"repo": repo, "url": f"https://huggingface.co/datasets/{repo}"}


def upload_images(dataset: str, repo: str, private: bool) -> dict:
    """Push one wrist image set (grasp_verify, handoff_grab or yogurt_detection) to the Hub as an image folder
    the dataset viewer understands: the pictures as they are on disk, a metadata.jsonl with a row per picture
    (the label and burst; for the detector its boxes, COCO-style pixels), the detector's YOLO labels/ and a
    card. The repository ends up holding exactly this set: pictures deleted here are deleted there too."""
    import huggingface_hub as hub
    from PIL import Image

    if dataset not in collect.IMAGE_SETS:
        raise ValueError(f"unknown image set {dataset}")
    if not isinstance(repo, str) or not HUB_REPO.fullmatch(repo):
        raise ValueError("the Hub repository is <user or organisation>/<name>, e.g. alice/yogurt-cups")
    if not isinstance(private, bool):
        raise ValueError("private must be true or false")
    if not hub_status()["logged_in"]:
        raise RuntimeError("log in to Hugging Face first")
    root, detector = collect.DATA / dataset, dataset == "yogurt_detection"
    rows, files, counts = [], {}, {}
    for label in collect.IMAGE_SETS[dataset]:
        folder = root / label
        bursts = sorted(b for b in folder.iterdir() if b.is_dir() and collect.NAME.fullmatch(b.name)) \
            if folder.is_dir() else []
        for burst in bursts:
            for image in sorted(burst.glob("*.jpg")):
                name = image.relative_to(root).as_posix()
                files[name] = image
                row = {"file_name": name, "burst": burst.name}
                if detector:
                    boxes = collect._box(image)
                    with Image.open(image) as im:
                        w, h = im.size
                    found = boxes if isinstance(boxes, list) else []
                    row["labelled"] = boxes is not None
                    row["objects"] = {"bbox": [[round(x1 * w, 1), round(y1 * h, 1), round((x2 - x1) * w, 1),
                                                round((y2 - y1) * h, 1)] for x1, y1, x2, y2, _ in found],
                                      "category": [b[4] for b in found]}
                    if boxes is not None:
                        label_file = collect._label_file(image)
                        files[label_file.relative_to(root).as_posix()] = label_file
                    counts["labelled"] = counts.get("labelled", 0) + (boxes is not None)
                    counts["cups"] = counts.get("cups", 0) + len(found)
                else:
                    row["label"] = label
                counts[label] = counts.get(label, 0) + 1
                rows.append(row)
    if not rows:
        raise RuntimeError(f"{dataset} has no pictures yet")
    metadata = "".join(json.dumps(r) + "\n" for r in rows).encode()
    card = _image_card(dataset, repo, counts, len({r["burst"] for r in rows})).encode()

    api = hub.HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    keep = set(files) | {"metadata.jsonl", "README.md", ".gitattributes"}
    stale = [f for f in api.list_repo_files(repo, repo_type="dataset") if f not in keep]
    ops = [hub.CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in files.items()]
    ops += [hub.CommitOperationAdd(path_in_repo="metadata.jsonl", path_or_fileobj=metadata),
            hub.CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card)]
    ops += [hub.CommitOperationDelete(path_in_repo=f) for f in stale]
    api.create_commit(repo, ops, repo_type="dataset", commit_message=f"Yo-gurt Lab: {dataset}, {len(rows)} pictures")
    log.info("uploaded %s (%d pictures, %d stale files removed) to https://huggingface.co/datasets/%s",
             dataset, len(rows), len(stale), repo)
    return {"repo": repo, "url": f"https://huggingface.co/datasets/{repo}", "pictures": len(rows),
            "removed": len(stale)}


def _image_card(dataset: str, repo: str, counts: dict, bursts: int) -> str:
    if dataset == "yogurt_detection":
        what = (f"{counts.get('images', 0)} wrist-camera pictures of cups, {counts.get('labelled', 0)} of them "
                f"labelled ({counts.get('cups', 0)} cup boxes in all), in {bursts} bursts. Classes: `cup` (0) and `held_cup` (1, the cup in the gripper's jaws).")
        columns = ("- `objects`: `bbox` as [x, y, width, height] in pixels (COCO style) and `category` (0 = cup, 1 = held_cup)\n"
                   "- `labelled`: false for pictures nobody has boxed yet. Leave those out when training: they "
                   "have no boxes, which would teach \"no cup here\"\n"
                   "- `labels/` holds the same boxes in YOLO format, mirroring `images/`")
        task = "object-detection"
    else:
        what = ", ".join(f"{n} {label}" for label, n in counts.items()) + f" wrist-camera pictures in {bursts} bursts."
        columns = "- `label`: the class (also the top folder of each picture)"
        task = "image-classification"
    return f"""---
tags: [yo-gurt, so101, robotics]
task_categories: [{task}]
---
# {repo.split("/")[1]}

`{dataset}` from the Yo-gurt Lab: {what}

Columns of `metadata.jsonl`, besides `file_name`:
- `burst`: the Start/Stop recording the picture came from. Pictures in one burst are nearly the same,
  so hold out whole bursts (not single pictures) to test a model.
{columns}

To train with the Yo-gurt repository, download this into `data/{dataset}/` and run
`{collect.TRAIN[dataset]}`.
"""


def _sizes_mb(path: Path) -> tuple[float, float]:
    """(all its files, the part shared with other datasets by hard links), in MB."""
    total = shared = 0
    for f in path.rglob("*"):
        if f.is_file():
            st = f.stat()
            total += st.st_size
            shared += st.st_size if st.st_nlink > 1 else 0
    return round(total / 1e6, 1), round(shared / 1e6, 1)


def _collections() -> dict[str, dict]:
    """Every collection, by name: its manifest."""
    if not root().is_dir():
        return {}
    return {p.name: m for p in root().iterdir() if NAME.fullmatch(p.name) and (m := _manifest(p)) is not None}


def list_datasets(recording: str | None = None) -> list[dict]:
    """Every dataset, newest first. The one a session is writing into is not read (its files are open)."""
    out = []
    if not root().is_dir():
        return out
    for path in root().iterdir():
        if not (NAME.fullmatch(path.name) and (path / "meta" / "info.json").is_file()):
            continue
        try:
            info = _info(path)
        except Exception as e:
            out.append({"name": path.name, "episodes": 0, "frames": 0, "problem": f"Unreadable meta/info.json: {e}",
                        "modified": path.stat().st_mtime})
            continue
        out.append({"name": path.name, "episodes": info.get("total_episodes", 0), "kind": kind(path),
                    "frames": info.get("total_frames", 0), "recording": path.name == recording,
                    "collection": is_collection(path),
                    "problem": None if path.name == recording else _problem(path, info),
                    "modified": (path / "meta" / "info.json").stat().st_mtime})
    out.sort(key=lambda d: d["modified"], reverse=True)
    return out


def total_episodes() -> int:
    return sum(d["episodes"] for d in list_datasets() if not d["problem"] and not d["collection"])


def train_command(name: str) -> str:
    """The same ACT training for either kind of demonstration; KINDS says which models entry then uses it."""
    return (f"lerobot-train --dataset.repo_id={repo_id(name)} --dataset.root=data/grasp_act/{name} "
            f"--policy.type=act --policy.device=cuda --policy.push_to_hub=false "
            f"--output_dir=outputs/act_{name} --steps=60000 --batch_size=8 --wandb.enable=false")


def describe(name: str) -> dict:
    """One dataset with its episodes, for the browser."""
    path = dataset_dir(name)
    info = _info(path)
    base = {"name": name, "repo_id": repo_id(name), "path": f"data/grasp_act/{name}", "fps": info["fps"],
            "robot_type": info.get("robot_type"), "total_episodes": info.get("total_episodes", 0),
            "total_frames": info.get("total_frames", 0), "cameras": _cameras(info),
            **dict(zip(("size_mb", "shared_mb"), _sizes_mb(path))),
            # changes whenever the dataset is rewritten: the browser adds it to video addresses
            "version": (path / "meta" / "info.json").stat().st_mtime_ns,
            "train_command": train_command(name),
            # where the trained policy goes: lerobot-train writes outputs/act_<name>/checkpoints/<step>/pretrained_model
            "kind": kind(path), "use_as": KINDS[kind(path)]["model"], "relative_pan": relative_pan(path),
            "collection": collection_status(name),  # None unless this is a collection
            "in_collections": sorted(c for c, m in _collections().items() if name in m["datasets"])}
    problem = _problem(path, info)
    if problem:
        return {**base, "problem": problem, "episodes": []}
    all_marks, edits = marks(path), cleaning(path)
    marked, corrected = all_marks["perturbed"], all_marks["corrected"]
    # a collection's episodes say where they come from: [dataset, episode, first frame, end frame]
    origins = (_manifest(path) or {}).get("episodes", [])
    episodes = []
    for e in _episodes(path, info):
        edit = edits.get(e["index"], {})
        start, end = _kept_range(edit, e["length"])
        episodes.append({**e, "perturbed": e["index"] in marked, "corrected": e["index"] in corrected,
                         "disabled": bool(edit.get("disabled")),
                         "trim": edit.get("trim"), "kept_frames": end - start,
                         **({"source": origins[e["index"]]} if e["index"] < len(origins) else {})})
    usable = [e for e in episodes if not e["disabled"]]
    copy_info = root() / clean_name(name) / "meta" / "info.json"
    changed = [p for p in (path / CLEAN_FILE, path / "meta" / "info.json") if p.is_file()]
    return {**base, "problem": None, "episodes": episodes, "perturbed_episodes": len(marked),
            "corrected_episodes": len(corrected),
            "cleaning": {"edited": bool(edits), "usable_episodes": len(usable),
                         "usable_frames": sum(e["kept_frames"] for e in usable),
                         "is_copy": name.endswith(CLEAN_SUFFIX), "copy": clean_name(name),
                         # the copy is stale when the recording or its edits changed after it was made
                         "copy_time": copy_info.stat().st_mtime if copy_info.is_file() else None,
                         "edit_time": max((p.stat().st_mtime for p in changed), default=0)},
            "image_sizes": {cam: info["features"][CAMERA + cam]["shape"][:2] for cam in base["cameras"]}}


def joints(name: str, index: int) -> dict:
    """One episode's joint trace: what the leader commanded (action) and where the follower was (state)."""
    import pyarrow.parquet as pq

    path = dataset_dir(name)
    info = _info(path)
    episode = next((r for r in _episodes(path, info) if r["index"] == index), None)
    if episode is None:
        raise LookupError(f"{name} has no episode {index}")
    chunk, file = episode["data"]
    table = pq.read_table(path / info["data_path"].format(chunk_index=chunk, file_index=file),
                          columns=["episode_index", "frame_index", "action", "observation.state"],
                          filters=[("episode_index", "=", index)]).to_pydict()
    order = np.argsort(table["frame_index"])
    action = np.round(np.asarray(table["action"], dtype=float)[order], 2)
    state = np.round(np.asarray(table["observation.state"], dtype=float)[order], 2)
    names = [n.removesuffix(".pos") for n in info["features"]["action"]["names"]]
    return {"index": index, "fps": info["fps"], "names": names, "action": action.tolist(), "state": state.tolist()}


def video_file(name: str, camera: str, chunk: int, file: int) -> Path:
    path = dataset_dir(name)
    info = _info(path)
    if camera not in _cameras(info) or chunk < 0 or file < 0:
        raise LookupError("no such video")
    video = (path / info["video_path"].format(video_key=CAMERA + camera, chunk_index=chunk, file_index=file))
    if not video.resolve().is_relative_to(path.resolve()) or not video.is_file():
        raise LookupError("no such video")
    return video


def episode_frames(name: str, index: int, camera: str):
    """Yield one episode's video frames (BGR, as the cameras give them), in order. Several episodes share a
    video file: this seeks to the episode's own window and yields exactly its length in frames."""
    import av

    path = dataset_dir(name)
    info = _info(path)
    episode = next((r for r in _episodes(path, info) if r["index"] == index), None)
    if episode is None or camera not in episode["videos"]:
        raise LookupError(f"{name} has no {camera} video for episode {index}")
    v = episode["videos"][camera]
    video = video_file(name, camera, v["chunk"], v["file"])
    half = 0.5 / info["fps"]
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int(v["from"] / stream.time_base), stream=stream, backward=True)
        sent = 0
        for frame in container.decode(stream):
            if frame.time is None or frame.time < v["from"] - half:
                continue
            yield frame.to_ndarray(format="bgr24")
            sent += 1
            if sent == episode["length"]:
                return


class CubeScans:
    """The robot's cup detector run over the frames of recorded episodes, for the Lab's player: it draws every
    cup it finds on the video, and the moving averages of the one nearest the middle (the one a grasp goes for).
    The detector takes about a second a frame on the Pi's CPU, so a scan goes coarse to fine: every 32nd frame
    first, then every 16th, and so on down to every frame, and the player shows the nearest frame scanned so far.
    A scan runs in its own thread and hands out frames as they are done (the player polls); finished scans are
    kept until the dataset changes. A scan nobody has asked about for a while stops, and carries on if asked."""

    IDLE_S = 30.0
    STRIDES = (32, 16, 8, 4, 2, 1)

    def __init__(self, detect):
        self.detect = detect   # frame -> detections, best first (the robot's cup detector)
        self.scans: dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def get(self, name: str, index: int, camera: str) -> dict:
        """{total, found: [[frame, [[x1, y1, x2, y2, score, label], ...]], ...] in the order scanned, stride: how
        far apart the frames scanned so far are, complete, error}. Boxes are fractions of the picture."""
        path = dataset_dir(name)
        version = (path / "meta" / "info.json").stat().st_mtime_ns
        key = (name, version, index, camera)
        with self.lock:
            scan = self.scans.get(key)
            if scan is None:
                episode = next((r for r in _episodes(path, _info(path)) if r["index"] == index), None)
                if episode is None:
                    raise LookupError(f"{name} has no episode {index}")
                scan = {"found": [], "done": set(), "total": episode["length"], "stride": None, "complete": False,
                        "error": None, "stopped": True, "asked": time.monotonic()}
                self.scans[key] = scan
                for old in [k for k in self.scans if k[0] == name and k[1] != version]:
                    del self.scans[old]   # the dataset was rewritten: its old scans no longer match
            if scan["stopped"] and scan["error"] is None and not scan["complete"]:
                scan["stopped"] = False   # new, or left idle part-way: carry on from where it got to
                threading.Thread(target=self._run, args=(key, scan), name=f"cube-scan-{name}-{index}",
                                 daemon=True).start()
            scan["asked"] = time.monotonic()
            return {"total": scan["total"], "found": list(scan["found"]), "stride": scan["stride"],
                    "complete": scan["complete"], "error": scan["error"]}

    def _run(self, key: tuple, scan: dict) -> None:
        name, _, index, camera = key
        try:
            for stride in self.STRIDES:
                todo = [i for i in range(0, scan["total"], stride) if i not in scan["done"]]
                if todo:
                    wanted, length = set(todo), 0
                    for i, frame in enumerate(episode_frames(name, index, camera)):
                        length = i + 1
                        if i not in wanted:
                            continue   # decoding a frame is cheap next to looking for cups in it
                        if time.monotonic() - scan["asked"] > self.IDLE_S:
                            return   # the player moved on: get() starts it again if asked
                        height, width = frame.shape[:2]
                        boxes = [[round(d.box[0] / width, 4), round(d.box[1] / height, 4), round(d.box[2] / width, 4),
                                  round(d.box[3] / height, 4), round(d.score, 3), d.label]
                                 for d in self.detect(frame)]
                        scan["done"].add(i)
                        scan["found"].append([i, boxes])
                    scan["total"] = min(scan["total"], length) or scan["total"]   # a video a frame short of its index
                scan["stride"] = stride
            scan["complete"] = True
        except Exception as e:
            log.exception("finding the cups in %s episode %d", name, index)
            scan["error"] = str(e)
        finally:
            scan["stopped"] = True


def _chosen(name: str, indices, total: int) -> list[int]:
    if not isinstance(indices, list) or not indices \
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
        raise ValueError("choose at least one episode")
    chosen = sorted(set(indices))
    if chosen[0] < 0 or chosen[-1] >= total:
        raise ValueError(f"{name} has episodes 0 to {total - 1}")
    return chosen


def _carry_notes(out: Path, sources: list[tuple[Path, dict[int, int]]]) -> None:
    """Give the dataset written in `out` the DART marks and cleaning edits of the episodes it took from each
    source folder, renumbered by that source's {old index: new index}."""
    out_marks, edits = {key: set() for key in MARKS}, {}
    for src, renumber in sources:
        for key, marked in marks(src).items():
            out_marks[key] |= {renumber[i] for i in marked if i in renumber}
        edits.update({renumber[i]: e for i, e in cleaning(src).items() if i in renumber})
    _write_marks(out, out_marks)
    _write_cleaning(out, edits)


def _swap_in(staging: Path, changes: list[tuple[Path | None, Path]]) -> None:
    """Put each new folder in place of a live one (None: just take the live one away). The old folders go
    into `staging`, to be deleted with it. All or nothing: if a rename fails, the earlier ones are undone."""
    undo = []
    try:
        for k, (new, live) in enumerate(changes):
            if live.exists():
                aside = staging / f"old-{k}"
                live.rename(aside)
                undo.append((aside, live))
            if new is not None:
                new.rename(live)
                undo.append((live, new))
    except OSError:
        for src, dst in reversed(undo):
            src.rename(dst)
        raise


def delete_episodes(name: str, indices: list[int]) -> int:
    """Remove episodes; the ones after them are renumbered. Returns how many episodes are left.

    LeRobot writes the edited dataset into a staging folder (re-encoding any video file shared with a
    deleted episode); only when that succeeded is it swapped in, so a failure leaves the dataset as it was.
    """
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import delete_episodes as lerobot_delete

    path = dataset_dir(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    _not_collection(name, path, "delete the episodes in its datasets, or edit the collection to leave a dataset out")
    total = info["total_episodes"]
    chosen = _chosen(name, indices, total)
    if len(chosen) == total:
        raise ValueError("those are all of its episodes: delete the whole dataset instead")
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.delete-", dir=root()))
    try:
        lerobot_delete(LeRobotDataset(repo_id(name), root=path), chosen, output_dir=staging / "kept",
                       repo_id=repo_id(name))
        # the episodes after a deleted one move down: renumber the DART marks and cleaning edits the same way
        kept = [i for i in range(total) if i not in set(chosen)]
        _carry_notes(staging / "kept", [(path, {old: new for new, old in enumerate(kept)})])
        _swap_in(staging, [(staging / "kept", path)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    left = _info(path)["total_episodes"]
    log.info("deleted episodes %s from %s; %d left", chosen, name, left)
    return left


def _mergeable(target: dict, moving: dict, label: str = "these episodes") -> list[str]:
    """How a target dataset was recorded differently from the episodes moving into it (frame rate, robot,
    joints, picture size): empty if they can share one dataset. Video encoder settings may differ."""
    from lerobot.datasets.feature_utils import features_equal_for_merge

    out = []
    if target["fps"] != moving["fps"]:
        out.append(f"{target['fps']} fps ({label}: {moving['fps']} fps)")
    if target.get("robot_type") != moving.get("robot_type"):
        out.append(f"robot {target.get('robot_type')} ({label}: {moving.get('robot_type')})")
    if not features_equal_for_merge(target["features"], moving["features"]):
        ft, fm = target["features"], moving["features"]
        out += [f"{k} {ft.get(k, {}).get('shape')} ({label}: {fm.get(k, {}).get('shape')})"
                for k in sorted(ft.keys() | fm.keys())
                if any(ft.get(k, {}).get(f) != fm.get(k, {}).get(f) for f in ("dtype", "shape", "names"))] \
            or ["their recorded features differ"]
    return out


def move_episodes(name: str, indices: list[int], target: str, new: bool) -> dict:
    """Move episodes into another dataset, after its own episodes, or into a new dataset made for them.
    The episodes left behind are renumbered; moving every episode out removes the source dataset.

    LeRobot splits the source into a moved part and a kept part (re-encoding only video files that mix
    the two), then, for an existing target, merges the moved part after the target's episodes. All of it
    is written in a staging folder and swapped in at the end, so a failure leaves both datasets as they were.
    DART marks and cleaning edits travel with their episodes.
    """
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets, split_dataset

    path = dataset_dir(name)
    info = _info(path)
    if problem := _problem(path, info):
        raise RuntimeError(problem)
    total = info["total_episodes"]
    chosen = _chosen(name, indices, total)
    check_name(target)
    if not isinstance(new, bool):
        raise ValueError("new must be true or false")
    if target.lower() == name.lower():
        raise ValueError("choose a different dataset to move them into")
    if name.endswith(CLEAN_SUFFIX) or target.endswith(CLEAN_SUFFIX):
        raise ValueError(f"datasets ending in {CLEAN_SUFFIX} are cleaned copies, rewritten by Make cleaned copy: "
                         "move episodes between the original recordings instead")
    _not_collection(name, path, "move episodes between the datasets in it instead")
    if is_collection(root() / target):
        raise ValueError(f"{target} is a collection, made of other datasets: move the episodes into one of those, "
                         "or add this dataset to the collection")
    target_path = root() / target
    if new:
        if target_path.exists() or any(p.name.lower() == target.lower() for p in root().iterdir()):
            raise ValueError(f"a dataset called {target} already exists: choose another name, or move into it")
        before = 0
    else:
        target_path = dataset_dir(target)
        target_info = _info(target_path)
        if problem := _problem(target_path, target_info):
            raise RuntimeError(f"{target}: {problem}")
        _same_kind(target_path, path, target, name)
        if differences := _mergeable(target_info, info):
            raise ValueError(f"{target} was recorded differently, so these episodes cannot join it: "
                             + "; ".join(differences) + ". Move them into a new dataset instead.")
        before = target_info["total_episodes"]

    kept = [i for i in range(total) if i not in set(chosen)]
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.move-", dir=root()))
    try:
        parts = split_dataset(LeRobotDataset(repo_id(name), root=path),
                              {"moved": chosen, **({"kept": kept} if kept else {})}, output_dir=staging)
        notes = [(path, {old: before + new_index for new_index, old in enumerate(chosen)})]
        if new:
            result = staging / "moved"
        else:
            result = staging / "merged"
            merge_datasets([LeRobotDataset(repo_id(target), root=target_path), parts["moved"]], repo_id(target),
                           output_dir=result)
            notes.insert(0, (target_path, {i: i for i in range(before)}))
        _carry_notes(result, notes)
        _write_kind(result, kind(path), relative_pan(path))
        if kept:
            _carry_notes(staging / "kept", [(path, {old: new_index for new_index, old in enumerate(kept)})])
        _swap_in(staging, [(result, target_path), (staging / "kept" if kept else None, path)])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    target_total = _info(target_path)["total_episodes"]
    log.info("moved episodes %s from %s to %s (%s); %d left there, %d in %s", chosen, name, target,
             "new" if new else "appended", len(kept), target_total, target)
    return {"moved": len(chosen), "remaining": len(kept), "source_removed": not kept, "target": target,
            "target_episodes": target_total, "first": before}


def delete_dataset(name: str) -> None:
    path = dataset_dir(name)
    shutil.rmtree(path)
    log.info("deleted dataset %s", path)


# ---- recording ------------------------------------------------------------------------------


def settings(raw: dict, cfg) -> dict:
    """The recording form, checked. Mirrors LeLab's (dataset, task, episodes, episode time, reset time), plus
    the share of perturbed takes and whether each episode starts from the survey pose."""
    def number_value(label, value, low, high):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise ValueError(f"{label} must be a whole number")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}")
        return int(value)

    def number(key, low, high):
        return number_value(key.replace("_", " "), raw.get(key), low, high)

    name = check_name(raw.get("dataset"))
    what = raw.get("kind", "grasp")
    if what not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    task = str(raw.get("task") or "").strip() or (cfg.grasp.task if what == "grasp" else cfg.pour.task)
    new = bool(raw.get("new"))
    exists = (root() / name).exists()
    if new and exists:
        raise ValueError(f"a dataset called {name} already exists: choose another name, or Record more into it")
    if not new:
        path = dataset_dir(name)
        info = _info(path)
        if problem := _problem(path, info):
            raise RuntimeError(problem)
        _not_collection(name, path, "record into one of its datasets (or a new one, then add it to the collection)")
        _check_compatible(info, cfg)
        if kind(path) != what:
            raise ValueError(f"{name} holds {kind(path)} demonstrations, not {what}: record into another dataset")
    dart = raw.get("dart_percent", round(cfg.dart.fraction * 100))
    from_survey = raw.get("from_survey", False)
    lock_roll = raw.get("lock_roll", what == "grasp")
    level_start = raw.get("level_start", what == "pour")
    correct = raw.get("correct", False)
    if not all(isinstance(v, bool) for v in (from_survey, lock_roll, level_start, correct)):
        raise ValueError("from survey, lock roll, level start and correct must be true or false")
    if what == "pour" and (from_survey or lock_roll):
        raise ValueError("a pour starts with the cup already in the gripper (not from the survey pose), and it is "
                         "wrist_roll that tips it, so roll cannot be locked")
    if what == "grasp" and level_start:
        raise ValueError("level start is for pours: a grasp starts with the gripper empty")
    return {"dataset": name, "new": new, "task": task[:200], "kind": what,
            # shoulder_pan recorded relative to where each take starts: every new dataset; an older one goes on
            # recording the absolute pan, as it holds (RELATIVE_PAN)
            "relative_pan": True if new else relative_pan(path),
            # Grasp: keep wrist_roll where it is, as the robot's own grasp does (Arm.lock_roll); the leader's roll
            # is ignored and the recorded action carries the locked value.
            "lock_roll": lock_roll,
            # Pour: before each take the robot puts the held cup, level as it is, at pour.height_m (where Carry
            # leaves it), so the takes start as the robot's own pours will.
            "level_start": level_start,
            # True: each episode starts with Check (survey pose, find and centre the cup), as the robot's own
            # grasp does. False: it starts wherever the arm is, so takes can begin from any pose.
            "from_survey": from_survey,
            # Corrections (HG-DAgger): each take the trained policy drives first; Take over records only the
            # operator's correction from where the policy went wrong (marked "corrected", never DART-perturbed).
            "correct": correct,
            "dart_fraction": 0.0 if correct else number_value("dart percent", dart, 0, 100) / 100,
            "num_episodes": number("num_episodes", 1, 200),
            "episode_time_s": number("episode_time_s", 3, 600),
            "reset_time_s": number("reset_time_s", 0, 600)}  # 0 = wait for "Start Next Episode"


def features(cfg) -> dict:
    from lerobot.utils.feature_utils import hw_to_dataset_features

    names = {f"{j}.pos": float for j in JOINTS}
    size = (cfg.grasp.image_height, cfg.grasp.image_width, 3)
    return {**hw_to_dataset_features(names, "action"),
            **hw_to_dataset_features({**names, "wrist": size}, "observation")}


def _check_compatible(info: dict, cfg) -> None:
    """Appending only works with the same frame rate, joints and picture size the dataset was made with."""
    want, have = features(cfg), info["features"]
    differences = []
    if info["fps"] != cfg.grasp.fps:
        differences.append(f"{info['fps']} fps (config: {cfg.grasp.fps})")
    for key in want:
        if key not in have or list(have[key]["shape"]) != list(want[key]["shape"]) \
                or have[key].get("names") != want[key].get("names"):
            differences.append(f"{key} {have.get(key, {}).get('shape')} (config: {list(want[key]['shape'])})")
    if info.get("robot_type") != ROBOT_TYPE:
        differences.append(f"robot {info.get('robot_type')}")
    if differences:
        raise ValueError("this dataset was recorded differently, so new episodes cannot be added to it: "
                         + "; ".join(differences) + ". Record into a new dataset instead.")


# Encode the wrist video while the take is recorded instead of writing every frame as a PNG and encoding
# them all at End Episode. On the Pi the PNG round trip (write, read back twice, delete on the SD card) made
# a 10 s take take 6-8 s to save; streamed, it saves in about 0.3 s, for about one core while recording.
WRITE_OPTIONS = {"streaming_encoding": True}


class Session:
    """One recording session: the leader arm, the dataset being written and the counters the Lab shows.

    Every dataset operation takes `lock`, because Kill can close the session from the web server while
    the state machine is adding a frame in a worker thread.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.leader = None
        self.dataset = None
        self.starting = False
        self.settings: dict = {}
        self.phase = ""
        self.phase_id = 0  # counts phase changes, so the Lab plays each sound cue once
        self.phase_started = self.started = 0.0
        self.saved = 0
        self.policy_runs = self.fine = self.takeovers = 0   # correction sessions: how the policy did
        self.pan_zero: float | None = None   # the take's starting pan, recorded as 0 (relative_pan datasets)
        self.created = False
        self.last: dict | None = None  # what the previous session achieved, for the Lab's summary

    @property
    def open(self) -> bool:
        return self.dataset is not None

    @property
    def busy(self) -> bool:
        return self.starting or self.open

    def set_phase(self, phase: str) -> None:
        self.phase, self.phase_started, self.phase_id = phase, time.monotonic(), self.phase_id + 1

    def start(self, s: dict) -> None:
        """Connect the leader arm and create (or reopen) the dataset. Blocking."""
        from lerobot.datasets import LeRobotDataset

        path = root() / s["dataset"]
        leader = open_feetech("leader", self.cfg.leader.port, config.path(self.cfg.leader.calibration))
        try:
            if s["new"]:
                if path.exists():
                    raise ValueError(f"a dataset called {s['dataset']} already exists")
                root().mkdir(parents=True, exist_ok=True)
                try:
                    dataset = LeRobotDataset.create(repo_id(s["dataset"]), self.cfg.grasp.fps,
                                                    features=features(self.cfg), root=path, robot_type=ROBOT_TYPE,
                                                    use_videos=True, image_writer_threads=4, **WRITE_OPTIONS)
                    _write_kind(path, s.get("kind", "grasp"), s.get("relative_pan", True))
                except Exception:
                    shutil.rmtree(path, ignore_errors=True)
                    raise
            else:
                _check_compatible(_info(dataset_dir(s["dataset"])), self.cfg)
                dataset = LeRobotDataset.resume(repo_id(s["dataset"]), root=path, image_writer_threads=4,
                                                **WRITE_OPTIONS)
        except Exception:
            leader.bus.disconnect(disable_torque=True)
            raise
        with self.lock:
            self.leader, self.dataset, self.settings, self.created = leader, dataset, s, s["new"]
            self.saved, self.last, self.started = 0, None, time.monotonic()
            self.policy_runs = self.fine = self.takeovers = 0
            self.set_phase("preparing")

    def leader_pose(self) -> dict[str, float]:
        with self.lock:
            if self.leader is None:
                raise RuntimeError("the recording session has ended")
            return self.leader.bus.sync_read("Present_Position", num_retry=3)

    def add(self, joints: dict[str, float], action: dict[str, float], frame: np.ndarray) -> None:
        """One frame of the take. With pan_zero set (relative_pan datasets) shoulder_pan, in the state and the
        action, is recorded relative to it, the take's starting pan (the policy then sees its own start as 0:
        GraspPolicy)."""
        zero = {"shoulder_pan": self.pan_zero or 0.0}
        with self.lock:
            if self.dataset is None:
                return
            self.dataset.add_frame({
                "observation.state": np.array([joints[j] - zero.get(j, 0.0) for j in JOINTS], dtype=np.float32),
                "action": np.array([action[j] - zero.get(j, 0.0) for j in JOINTS], dtype=np.float32),
                "observation.images.wrist": wrist_image(frame, self.cfg.grasp.image_width, self.cfg.grasp.image_height),
                "task": self.settings["task"],
            })

    def save(self, perturbed_take: bool = False, corrected: bool = False) -> int:
        """Keep the episode just recorded. Returns how many episodes the dataset now has."""
        with self.lock:
            self.dataset.save_episode()
            self.saved += 1
            total = self.dataset.meta.total_episodes
            if perturbed_take or corrected:
                path = root() / self.settings["dataset"]
                m = marks(path)
                m["perturbed" if perturbed_take else "corrected"].add(total - 1)
                _write_marks(path, m)
            return total

    def discard(self) -> None:
        with self.lock:
            self._discard()

    def _discard(self) -> None:
        if self.dataset is None or not self.dataset.has_pending_frames():
            return
        # LeRobot deletes the take's frame folder without waiting for its image writer, and the next take
        # reuses that folder: frames still in the queue would end up in the next episode's video.
        writer = self.dataset.writer.image_writer
        if writer is not None:
            writer.wait_until_done()
        self.dataset.clear_episode_buffer()

    def close(self, reason: str) -> None:
        """End the session: drop any unsaved take, finalise the dataset (it is unreadable until then) and
        let go of the leader arm. A dataset this session created and saved nothing into is removed."""
        with self.lock:
            if self.dataset is None:
                return
            name, dataset, leader = self.settings["dataset"], self.dataset, self.leader
            self.dataset = self.leader = None
            note = None
            try:
                if dataset.has_pending_frames():
                    writer = dataset.writer.image_writer
                    if writer is not None:
                        writer.wait_until_done()
                    dataset.clear_episode_buffer()
                dataset.finalize()
                total = dataset.meta.total_episodes
                if self.created and total == 0:
                    shutil.rmtree(root() / name, ignore_errors=True)
                    note = f"nothing was saved, so {name} was not kept"
            except Exception as e:
                log.exception("closing dataset %s", name)
                total, note = None, f"the dataset could not be finalised: {e}"
            finally:
                try:
                    leader.bus.disconnect(disable_torque=True)
                except Exception as e:
                    log.warning("closing the leader arm: %s", e)
            self.last = {"dataset": name, "saved": self.saved, "total": total, "reason": reason, "note": note,
                         "policy_runs": self.policy_runs, "fine": self.fine, "takeovers": self.takeovers,
                         "kept": not (self.created and total == 0) and total is not None}
            log.info("recording session ended (%s): %s", reason, self.last)

    def status(self, paused: bool, switching: bool, paused_at: float = 0.0) -> dict:
        """`switching`: the robot is about to change state, which wipes button presses: report "preparing".
        `paused_at`: when Safe Stop was entered; a paused session's clock counts from then."""
        dataset = self.dataset  # read once: Kill may close the session at any moment
        if dataset is None:
            return {"open": False, "starting": self.starting, "last": self.last}
        s, now = self.settings, time.monotonic()
        phase = "preparing" if switching else "paused" if paused else self.phase
        limit = {"recording": s["episode_time_s"], "policy": s["episode_time_s"],
                 "resetting": s["reset_time_s"] or None}.get(phase)
        return {"open": True, "starting": False, "last": None, **s, "phase": phase,
                "phase_id": 0 if switching else -self.phase_id if paused else self.phase_id,
                "episode": min(self.saved + self.fine + 1, s["num_episodes"]), "saved": self.saved,
                "done": self.saved + self.fine >= s["num_episodes"], "dataset_episodes": dataset.meta.total_episodes,
                "policy_runs": self.policy_runs, "fine": self.fine, "takeovers": self.takeovers,
                "phase_elapsed_s": round(now - (paused_at if phase == "paused" else self.phase_started), 1),
                "phase_limit_s": limit,
                "session_elapsed_s": round(now - self.started, 1)}
