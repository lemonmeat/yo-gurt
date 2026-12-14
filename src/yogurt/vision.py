"""What the cameras see.

Base camera:  faces, where each one is (as a shoulder_pan angle) and how much its mouth is moving.
Wrist camera: yogurt cups (detector) and yes/no questions about the gripper (classifiers).
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

YUNET = Path(__file__).parent / "assets" / "face_detection_yunet_2023mar.onnx"
SFACE = Path(__file__).parent / "assets" / "face_recognition_sface_2021dec.onnx"
DETECT_WIDTH = 640      # faces are found on a frame shrunk to this width
PATCH = (32, 24)        # mouth / eye patches are compared at this size
MOUTH_HISTORY_S = 12.0

log = logging.getLogger("yogurt.vision")


def bearing_deg(x: float, width: int, hfov_deg: float) -> float:
    """Angle of image column x from the optical axis; positive = right of centre."""
    focal = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return math.degrees(math.atan((x - width / 2) / focal))


def column_for(bearing: float, width: int, hfov_deg: float) -> float:
    """Image column of a bearing (the inverse of bearing_deg)."""
    focal = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return width / 2 + focal * math.tan(math.radians(max(-85.0, min(85.0, bearing))))


class Lens:
    """Where each column of a camera's picture points. A wide-angle lens is not a pinhole: the further out in the
    picture, the more it squeezes the view, so a cup's box moves across the picture in uneven steps as the arm turns,
    and the pinhole formula (bearing_deg) puts cups near the sides at the wrong angle. Until measured, the pinhole
    guess stands. Measured, the bearing is an odd polynomial a1 u + a3 u^3 + a5 u^5 of u, the column from the centre
    as a fraction of half the width, fitted to pictures of a cup taken at known turns of the arm (Calibrate lens,
    and every time Check or a click on a cup centres one)."""

    def __init__(self, hfov_deg: float, coeffs: list[float] | None = None, info: str = ""):
        self.hfov_deg, self.coeffs, self.info = hfov_deg, coeffs, info
        self._u = np.linspace(-1.0, 1.0, 801)
        self._b = np.array([self._bearing_u(u) for u in self._u])

    @property
    def measured(self) -> bool:
        return self.coeffs is not None

    def _bearing_u(self, u: float) -> float:
        if self.coeffs is None:
            return bearing_deg((u + 1) / 2, 1, self.hfov_deg)
        a1, a3, a5 = self.coeffs
        return a1 * u + a3 * u ** 3 + a5 * u ** 5

    def bearing(self, x: float, width: int) -> float:
        """Angle of image column x from the optical axis; positive = right of centre."""
        return self._bearing_u((x - width / 2) / (width / 2))

    def column(self, bearing: float, width: int) -> float:
        """Image column of a bearing (the inverse of bearing)."""
        return width / 2 + float(np.interp(bearing, self._b, self._u)) * width / 2

    def u_for(self, bearing: float) -> float:
        return float(np.interp(bearing, self._b, self._u))

    @staticmethod
    def fit(samples: list[tuple[float, float]], hfov_deg: float) -> Lens | str:
        """The lens from (u, true bearing) pairs; a reason instead when they cannot pin it down."""
        if len(samples) < 8 or max(abs(u) for u, _ in samples) < 0.5:
            return f"{len(samples)} pictures, none far enough from the centre: need 8, some past half way out"
        u = np.array([u for u, _ in samples])
        b = np.array([b for _, b in samples])
        basis = np.stack([u, u ** 3, u ** 5], axis=1)
        coeffs, *_ = np.linalg.lstsq(basis, b, rcond=None)
        lens = Lens(hfov_deg, [float(c) for c in coeffs])
        if np.any(np.diff(lens._b) <= 0):
            return "the fitted lens folds back on itself: the pictures disagree (was a different cup picked up?)"
        rms = float(np.sqrt(np.mean((basis @ coeffs - b) ** 2)))
        pinhole = Lens(hfov_deg)
        rms_pin = float(np.sqrt(np.mean([(pinhole._bearing_u(x) - y) ** 2 for x, y in samples])))
        lens.info = (f"measured from {len(samples)} pictures: off by {rms:.1f}° on average (the pinhole guess: "
                     f"{rms_pin:.1f}°); the picture's side is {lens._bearing_u(1.0):.0f}° out")
        return lens

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"coeffs": self.coeffs, "info": self.info}, indent=1))

    @staticmethod
    def load(path, hfov_deg: float) -> Lens:
        try:
            data = json.loads(Path(path).read_text())
            return Lens(hfov_deg, data["coeffs"], data.get("info", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return Lens(hfov_deg)


def gripper_box_pixels(width: int, height: int, box) -> tuple[int, int, int, int]:
    """The gripper box (config gripper_box) in pixels: a square of side box["size"] x the picture height,
    centred at (box["x"] x width, box["y"] x height), moved inside the picture if it would stick out.
    Fractions, so it fits any resolution."""
    side = min(round(box["size"] * height), width, height)
    x1 = min(max(round(box["x"] * width - side / 2), 0), width - side)
    y1 = min(max(round(box["y"] * height - side / 2), 0), height - side)
    return x1, y1, x1 + side, y1 + side


# ---- faces ----------------------------------------------------------------------------------
# The base camera turns with shoulder_pan, so a face's place in the picture changes whenever the arm
# turns. Faces are therefore kept by `pan`: the shoulder_pan angle that points the arm at them, which
# stays put when the camera turns. The caller turns picture bearings into pans (update's to_pan).

FOLLOW_S = 1.5          # a face missing longer than this is no longer followed frame to frame, only remembered
LOOK_EVERY_S = 1.0      # how often a followed face's look is refreshed (SFace takes tens of ms per face on the Pi)


@dataclass
class Face:
    id: int
    box: tuple[int, int, int, int]              # x, y, w, h in frame pixels, where it was last seen
    pan: float                                  # shoulder_pan angle that points the arm at it
    tilt: float                                 # degrees below the camera's axis (negative = above)
    size: float                                 # face width, degrees
    seen: float                                 # time.monotonic() of the last sighting
    mouth: float = 0.0                          # smoothed mouth movement, 0 = still
    points: np.ndarray | None = None            # smoothed landmarks: eyes, nose, mouth corners
    history: deque = field(default_factory=deque)  # (time, raw mouth movement)
    patches: tuple | None = None                # last mouth and eye patches
    look: np.ndarray | None = None              # what the face looks like: SFace embedding, unit length
    looked: float = 0.0                         # time.monotonic() of the last look refresh

    def mouth_since(self, since: float) -> float:
        """Average mouth movement since a moment in the past (e.g. since the wake word began)."""
        values = [v for t, v in self.history if t >= since]
        return float(np.mean(values)) if values else 0.0


def _patch(gray: np.ndarray, cx: float, cy: float, w: float, h: float) -> np.ndarray | None:
    x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0] or x1 - x0 < 6 or y1 - y0 < 4:
        return None
    patch = cv2.resize(gray[y0:y1, x0:x1], PATCH, interpolation=cv2.INTER_AREA).astype(np.float32)
    return (patch - patch.mean()) / (patch.std() + 10.0)


class FaceTracker:
    """Finds faces with OpenCV's YuNet, follows them from frame to frame, recognises them when they come
    back into view, and measures mouth movement.

    Same person = a face within about a face width of where a face was seen in the last FOLLOW_S. Any other
    face is compared, by what it looks like (OpenCV's SFace embedding), with every face seen in the last
    forget_s: one alike enough (cosine similarity >= same_face) is that person back, wherever they are now.
    Otherwise it is someone new. Embeddings are biometric data: they live only in these Face objects, in
    memory, and go when the face is forgotten. Nothing here is written to disk or sent to the web page.

    Mouth movement = how much the mouth patch changes between frames, minus how much the eye patch
    changes (which cancels head motion and camera noise). Talking makes it rise; a still or merely
    nodding face stays near zero.
    """

    def __init__(self, hfov_deg: float, forget_s: float = 300.0, same_face: float = 0.36):
        self.hfov_deg, self.forget_s, self.same_face = hfov_deg, forget_s, same_face
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (DETECT_WIDTH, DETECT_WIDTH), 0.7, 0.3, 20)
        self.recognizer = cv2.FaceRecognizerSF.create(str(SFACE), "")
        self.faces: dict[int, Face] = {}
        self.lock = threading.Lock()   # update() runs in a worker thread; readers take the lock too
        self._next_id = 1
        self._last = 0.0

    def update(self, frame: np.ndarray, to_pan) -> None:
        """to_pan(bearing) -> the shoulder_pan that points at a bearing in this frame (where it was taken)."""
        with self.lock:
            self._update(frame, to_pan)

    def _update(self, frame: np.ndarray, to_pan) -> None:
        now = time.monotonic()
        dt, self._last = min(now - self._last, 0.5), now
        height, width = frame.shape[:2]
        scale = DETECT_WIDTH / width
        small = cv2.resize(frame, (DETECT_WIDTH, round(height * scale)), interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.detector.detect(small)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        focal = (width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

        sightings, rows = [], []   # rows: YuNet's box + landmarks in full-frame pixels, for SFace
        for row in found if found is not None else []:
            rows.append(np.concatenate([row[:14] / scale, row[14:]]).astype(np.float32))
            x, y, w, h = rows[-1][:4].tolist()
            sightings.append(Face(
                0, (int(x), int(y), int(w), int(h)), to_pan(bearing_deg(x + w / 2, width, self.hfov_deg)),
                math.degrees(math.atan((y + h / 2 - height / 2) / focal)), math.degrees(2 * math.atan(w / 2 / focal)),
                now, points=rows[-1][4:14].reshape(5, 2)))

        # 1. Faces followed a moment ago: the nearest sighting within about a face width. Their pan stays put
        #    while the camera turns, so turning does not lose them.
        pairs = []
        for i, new in enumerate(sightings):
            for old in self.faces.values():
                gap = math.hypot(new.pan - old.pan, new.tilt - old.tilt)
                if now - old.seen <= FOLLOW_S and gap < max(new.size, old.size):
                    pairs.append((gap, i, old.id))
        matched = _pair(pairs, {})
        followed = set(matched)
        # 2. Anyone else: does it look like a face not accounted for (out of view, or missed for a moment)?
        pairs = []
        for i, new in enumerate(sightings):
            if i not in matched:
                new.look, new.looked = self._look(frame, rows[i]), now
                for old in self.faces.values():
                    if old.id not in matched.values() and (alike := float(new.look @ old.look)) >= self.same_face:
                        pairs.append((-alike, i, old.id))
        _pair(pairs, matched)

        for i, new in enumerate(sightings):
            if i not in matched:
                face = new
                face.id, self._next_id = self._next_id, self._next_id + 1
                self.faces[face.id] = face
            else:
                face = self.faces[matched[i]]
                if i in followed:  # smooth the landmarks, after moving the old ones with the face
                    shift = np.subtract(_centre(new.box), _centre(face.box))
                    face.points = 0.5 * (face.points + shift) + 0.5 * new.points
                    if now - face.looked >= LOOK_EVERY_S:
                        new.look, face.looked = self._look(frame, rows[i]), now
                else:  # recognised: start afresh, the old mouth patches are from another view
                    log.info("face #%d is back (looks %.2f alike, %.0f deg from where it was last seen)",
                             face.id, float(new.look @ face.look), abs(new.pan - face.pan))
                    face.points, face.patches = new.points, None
                if new.look is not None:  # a running average, so one bad view cannot change who it is
                    face.look = _unit(0.8 * face.look + 0.2 * new.look)
                face.box, face.pan, face.tilt, face.size, face.seen = new.box, new.pan, new.tilt, new.size, now
            self._measure_mouth(face, gray, now, dt)

        for face in list(self.faces.values()):
            if now - face.seen > self.forget_s:
                del self.faces[face.id]

    def _look(self, frame: np.ndarray, row: np.ndarray) -> np.ndarray:
        """SFace embedding of one face: straightened by its landmarks to 112 x 112, then 128 numbers."""
        return _unit(self.recognizer.feature(self.recognizer.alignCrop(frame, row))[0])

    def visible(self, max_age_s: float = 0.5) -> list[Face]:
        """Faces seen in the last moment, left to right."""
        now = time.monotonic()
        with self.lock:
            return sorted((f for f in self.faces.values() if now - f.seen <= max_age_s), key=lambda f: f.pan)

    def known(self) -> list[Face]:
        """Every face still remembered, in view or not."""
        with self.lock:
            return sorted(self.faces.values(), key=lambda f: f.pan)

    def speaker(self, audio_pan: float | None, since: float, sigma_deg: float) -> Face | None:
        faces = self.visible()
        with self.lock:
            return pick_speaker(faces, audio_pan, since, sigma_deg)

    def _measure_mouth(self, face: Face, gray: np.ndarray, now: float, dt: float) -> None:
        right_eye, left_eye, _, right_mouth, left_mouth = face.points
        eye_gap = float(np.linalg.norm(left_eye - right_eye))
        eyes, mouth = (right_eye + left_eye) / 2, (right_mouth + left_mouth) / 2
        patches = (
            _patch(gray, mouth[0], mouth[1] + 0.1 * eye_gap, 1.3 * eye_gap, 0.9 * eye_gap),
            _patch(gray, eyes[0], eyes[1], 1.6 * eye_gap, 0.6 * eye_gap),
        )
        raw = 0.0
        if face.patches and all(p is not None for p in patches + face.patches):
            mouth_change = float(np.abs(patches[0] - face.patches[0]).mean())
            eye_change = float(np.abs(patches[1] - face.patches[1]).mean())
            raw = max(0.0, mouth_change - eye_change)
        face.patches = patches
        face.mouth += (raw - face.mouth) * min(1.0, dt / 0.4)
        face.history.append((now, raw))
        while face.history and now - face.history[0][0] > MOUTH_HISTORY_S:
            face.history.popleft()


class Perf:
    """How long something takes (ms, smoothed) and how often it runs (per second, over its last 30 runs)."""

    def __init__(self):
        self.ms, self.count, self.times = 0.0, 0, deque(maxlen=30)

    def add(self, ms: float) -> None:
        self.ms = ms if not self.count else 0.9 * self.ms + 0.1 * ms
        self.count += 1
        self.times.append(time.monotonic())

    @property
    def per_s(self) -> float:
        t = self.times
        if len(t) < 2 or time.monotonic() - t[-1] > 1.0:   # stopped: not running in this state
            return 0.0
        return (len(t) - 1) / max(t[-1] - t[0], 1e-6)

    def status(self) -> dict:
        return {"ms": round(self.ms, 1), "per_s": round(self.per_s, 1), "runs": self.count}


@dataclass
class PixelFace:
    """A face on the wrist camera, kept in that camera's pixels: where it is in the picture, not a direction."""
    id: int
    box: tuple[int, int, int, int]   # x, y, w, h in wrist-frame pixels
    seen: float                      # time.monotonic() of the last sighting
    base_id: int | None = None       # the base-camera face it is taken to be (the same person), if any
    alike: float = 0.0               # SFace cosine to the most alike recent base-camera face
    candidates: list = field(default_factory=list)   # [(base id, cosine)], most alike first (top 3)
    score: float = 0.0               # YuNet's confidence that this is a face
    quality: str = ""                # "ok", or why its look was not refreshed: "edge" (cut off), "small"
    look: np.ndarray | None = None   # SFace embedding (memory only, like FaceTracker's)
    looked: float = 0.0


class PixelFaceTracker:
    """YuNet faces on the wrist camera, kept by pixel position. A face within about a face width of one seen in the
    last FOLLOW_S is the same face; any other is new; a face out of sight for FOLLOW_S is forgotten (the camera
    moves with the arm, so an old pixel position means nothing). Each face is named after the base-camera face it
    looks like (SFace, refreshed every LOOK_EVERY_S). It times itself (detect, look) to judge its cost on the Pi.

    Naming (cfg = the wrist_faces section of robot.yaml): only base faces seen in the last recent_s are candidates;
    a wrist face takes a base face's id when it is at least same_face alike and margin more alike than the next
    candidate, each base face going to one wrist face at most (the most alike). A face cut off by the picture's
    edge or narrower than min_size_px keeps its old look: those views make poor embeddings."""

    def __init__(self, cfg):
        self.same_face, self.margin, self.recent_s, self.min_size_px = (
            cfg.same_face, cfg.margin, cfg.recent_s, cfg.min_size_px)
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (DETECT_WIDTH, DETECT_WIDTH), 0.7, 0.3, 20)
        self.recognizer = cv2.FaceRecognizerSF.create(str(SFACE), "")
        self.faces: dict[int, PixelFace] = {}
        self.lock = threading.Lock()
        self._next_id = 1
        self.detect, self.look = Perf(), Perf()   # YuNet per frame, SFace per face looked at

    def update(self, frame: np.ndarray, known: list[Face]) -> None:
        """known: the base camera's remembered faces, to name the wrist faces after."""
        started = time.monotonic()
        height, width = frame.shape[:2]
        scale = DETECT_WIDTH / width
        small = cv2.resize(frame, (DETECT_WIDTH, round(height * scale)), interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.detector.detect(small)
        self.detect.add((time.monotonic() - started) * 1000)
        rows = [np.concatenate([row[:14] / scale, row[14:]]).astype(np.float32)
                for row in (found if found is not None else [])]
        with self.lock:
            now = time.monotonic()
            pairs = []
            for i, row in enumerate(rows):
                x, y, w, h = row[:4].tolist()
                for old in self.faces.values():
                    gap = math.dist((x + w / 2, y + h / 2), _centre(old.box))
                    if now - old.seen <= FOLLOW_S and gap < max(w, old.box[2]):
                        pairs.append((gap, i, old.id))
            matched = _pair(pairs, {})
            for i, row in enumerate(rows):
                box = tuple(int(v) for v in row[:4])
                if i in matched:
                    face = self.faces[matched[i]]
                    face.box, face.seen = box, now
                else:
                    face = self.faces[self._next_id] = PixelFace(self._next_id, box, now)
                    self._next_id += 1
                x, y, w, h = box
                face.score = float(row[14])
                face.quality = ("edge" if x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2
                                else "small" if w < self.min_size_px else "ok")
                if face.quality == "ok" and (face.look is None or now - face.looked >= LOOK_EVERY_S):
                    t = time.monotonic()
                    look = _unit(self.recognizer.feature(self.recognizer.alignCrop(frame, row))[0])
                    self.look.add((time.monotonic() - t) * 1000)
                    face.look = look if face.look is None else _unit(0.8 * face.look + 0.2 * look)
                    face.looked = now
            for face in list(self.faces.values()):
                if now - face.seen > FOLLOW_S:
                    del self.faces[face.id]
            self._name(known, now)

    def _name(self, known: list[Face], now: float) -> None:
        """Which base-camera face is each wrist face? See the class docstring."""
        recent = [k for k in known if k.look is not None and now - k.seen <= self.recent_s]
        pairs = []
        for face in self.faces.values():
            face.base_id = None
            ranked = sorted(((float(face.look @ k.look), k.id) for k in recent), reverse=True) \
                if face.look is not None else []
            face.candidates = [(i, round(a, 2)) for a, i in ranked[:3]]
            face.alike = ranked[0][0] if ranked else 0.0
            if ranked and ranked[0][0] >= self.same_face and \
                    (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= self.margin):
                pairs.append((-ranked[0][0], face.id, ranked[0][1]))
        taken = set()
        for _, wrist_id, base_id in sorted(pairs):   # most alike first; each base face goes to one wrist face
            if base_id not in taken:
                self.faces[wrist_id].base_id = base_id
                taken.add(base_id)

    def visible(self, max_age_s: float = 0.5) -> list[PixelFace]:
        now = time.monotonic()
        with self.lock:
            return [f for f in self.faces.values() if now - f.seen <= max_age_s]


def _pair(pairs: list[tuple], matched: dict[int, int]) -> dict[int, int]:
    """Greedy matching: (score, sighting, face id) best (lowest) score first, each side used once."""
    for _, i, face_id in sorted(pairs):
        if i not in matched and face_id not in matched.values():
            matched[i] = face_id
    return matched


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _centre(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def pick_speaker(faces: list[Face], audio_pan: float | None, since: float, sigma_deg: float) -> Face | None:
    """Who said it? The face whose mouth moved most while the voice was heard, and that sits
    where the microphones heard the voice. Each cue scores 0..1; the best total wins."""
    if not faces:
        return None
    mouths = [f.mouth_since(since) for f in faces]
    top = max(mouths)

    def score(face: Face, mouth: float) -> float:
        total = mouth / top if top > 0.02 else 0.0
        if audio_pan is not None:
            total += math.exp(-0.5 * ((face.pan - audio_pan) / sigma_deg) ** 2)
        return total

    return max(zip(faces, mouths, strict=True), key=lambda pair: score(*pair))[0]


# ---- wrist camera models --------------------------------------------------------------------


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels
    score: float
    label: str

    @property
    def centre(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class YogurtDetector:
    """A YOLO detector exported by yogurt.train.detector. Keeps only the labels that mean 'yogurt cup'."""

    def __init__(self, model, labels: list[str]):
        self.model, self.labels = model, set(labels)
        names = model.meta["names"]  # a list, or Ultralytics' {index: name}
        self.names = {int(k): v for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}

    def detect(self, frame: np.ndarray, min_score: float, labels: list[str] | None = None) -> list[Detection]:
        """The detections of at least min_score; of `labels` if given, else of the labels this detector keeps."""
        wanted = self.labels if labels is None else set(labels)
        height, width = frame.shape[:2]
        mw, mh = self.model.width, self.model.height
        scale = min(mw / width, mh / height)
        nw, nh = round(width * scale), round(height * scale)
        dx, dy = (mw - nw) // 2, (mh - nh) // 2
        canvas = np.full((mh, mw, 3), 114, np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        outputs = self.model.run(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        if self.model.hailo:
            # HailoRT's built-in NMS: for each class, rows of [ymin, xmin, ymax, xmax, score] in 0..1.
            rows = [(x1 * mw, y1 * mh, x2 * mw, y2 * mh, score, cls)
                    for cls, dets in enumerate(outputs[0]) for y1, x1, y2, x2, score in dets]
        else:
            rows = outputs[0][0]  # Ultralytics end-to-end export: x1, y1, x2, y2, score, class
        detections = []
        for x1, y1, x2, y2, score, cls in rows:
            label = self.names.get(int(cls), str(int(cls)))
            if score >= min_score and label in wanted:
                box = (max(0, int((x1 - dx) / scale)), max(0, int((y1 - dy) / scale)),
                       min(width, int((x2 - dx) / scale)), min(height, int((y2 - dy) / scale)))
                detections.append(Detection(box, float(score), label))
        return sorted(detections, key=lambda d: -d.score)


class CubeTrack:
    """Where the cube has been in the last wrist frames: the detector runs on every new frame while someone
    watches a tracked wrist feed (the Lab's recording view), and this keeps each frame's top detection.

    average(n) is the simple moving average of the cube's centre over the last n frames: frames in which it was
    not seen are left out, and with no sighting in those n frames there is no average. Centres are fractions of
    the picture, so they draw on a feed of any size."""

    def __init__(self, keep: int = 100):
        self.frames: deque = deque(maxlen=keep)   # per frame: (x, y) of the cube's centre, or None
        self.box: tuple[float, float, float, float] | None = None   # newest detection, fractions of the picture
        self.score = 0.0
        self.fps = 0.0
        self.detect_ms = 0.0   # how long a detection takes, smoothed: if fps is low while this is small, the camera is the limit
        self._last = 0.0

    def clear(self) -> None:
        self.frames.clear()
        self.box, self.score, self.fps, self._last = None, 0.0, 0.0, 0.0

    def add(self, found: list[Detection], width: int, height: int) -> None:
        now = time.monotonic()
        if self._last:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self._last, 1e-3) if self.fps else 1 / max(now - self._last, 1e-3)
        self._last = now
        if not found:
            self.frames.append(None)
            self.box = None
            return
        x1, y1, x2, y2 = found[0].box
        self.box, self.score = (x1 / width, y1 / height, x2 / width, y2 / height), found[0].score
        self.frames.append(((x1 + x2) / 2 / width, (y1 + y2) / 2 / height))

    def average(self, n: int) -> tuple[float, float] | None:
        seen = [p for p in list(self.frames)[-n:] if p is not None]
        if not seen:
            return None
        return sum(p[0] for p in seen) / len(seen), sum(p[1] for p in seen) / len(seen)


class Classifier:
    """A two-class image classifier exported by yogurt.train.classifier; prob() is P(second class).

    If the model was trained on the gripper box (its .json has a "gripper_box"), the same square is cut
    out here, so the robot always sees what training saw."""

    def __init__(self, model):
        self.model = model
        self.classes = model.meta["classes"]
        # "crop" is the key models trained before the box was renamed wrote.
        self.gripper_box = model.meta.get("gripper_box", model.meta.get("crop"))

    def prob(self, frame: np.ndarray) -> float:
        if self.gripper_box:
            x1, y1, x2, y2 = gripper_box_pixels(frame.shape[1], frame.shape[0], self.gripper_box)
            frame = frame[y1:y2, x1:x2]
        small = cv2.resize(frame, (self.model.width, self.model.height), interpolation=cv2.INTER_AREA)
        logits = np.asarray(self.model.run(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))[0], dtype=np.float64).reshape(-1)
        odds = np.exp(logits - logits.max())
        return float(odds[1] / odds.sum())


class HeldCup:
    """Verify with the cup detector's "held_cup" label (the cup in the gripper's jaws), in place of a Classifier:
    prob() is the best held_cup score in the wrist picture, 0 if there is none. `detector` gives the loaded
    detector each time, so a reloaded one is used."""

    def __init__(self, detector):
        self.detector = detector

    def prob(self, frame: np.ndarray) -> float:
        return max((d.score for d in self.detector().detect(frame, 0.1, ["held_cup"])), default=0.0)
