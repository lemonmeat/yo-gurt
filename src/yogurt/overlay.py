"""Drawing on the two video feeds, so a person watching can see what the robot sees and why it moves.

Base camera:  every face with its role (REQUESTER / OTHER / TARGET) and mouth movement, the direction
              the microphones hear the voice from, and where the arm is pointing.
Both cameras: every cup Survey found, tagged with what it holds (coffee, milk, ... or TARGET) and what the drink
              in progress does with it (NOW, HELD, poured): on the wrist camera each detected cup's box is named
              by the direction it was seen in, and cups out of the picture's boxes get a marker along its top edge;
              on the base camera, markers along the bottom.
Wrist camera: cup detections, how far the cup is from the centre line, and the live answers of the
              grasp-verification and hand-off models; in Verify, Handoff and Safe Stop, the gripper box, the square of the picture both of those models look at
              (gripper_box).

The state and its 'why' sentence are not drawn here: the pages show them as text next to the feeds,
where they stay sharp (OpenCV's font blurs once the JPEG is scaled in the browser).
"""

import time

import cv2
import numpy as np

from . import pourflow, vision
from .fsm import WRIST_FACE_STATES

STREAM_WIDTH = 800
# The web pages' palette (Tailwind colours), in OpenCV's BGR order.
WHITE, GREY, BLACK = (255, 255, 255), (175, 163, 156), (0, 0, 0)
GREEN, BLUE, YELLOW = (94, 197, 34), (246, 130, 59), (11, 158, 245)
MAGENTA, ORANGE, RED = (239, 70, 217), (22, 115, 249), (68, 68, 239)
PURPLE = (247, 85, 168)
FONT = cv2.FONT_HERSHEY_SIMPLEX
# One colour per thing a cup can hold; static/index.html uses the same ones for its cup list.
# Coffee is a roast brown, not the orange that marks the arm.
SKY, PINK, COFFEE = (248, 189, 56), (182, 114, 244), (90, 131, 180)
CUP_COLOURS = {"coffee": COFFEE, "milk": WHITE, "sugar": SKY, "chocolate": PINK, "target": YELLOW, "unknown": GREY}


def _cup_text(tag: dict) -> tuple[str, tuple]:
    """A cup's tag: "2 milk NOW", "3 TARGET (guessed)", "1 coffee poured"; and its colour."""
    name = "TARGET" if tag["what"] == "target" else tag["what"]
    if tag["what"] == "unknown":   # found by Survey, not yet named by the layout: where it stands
        name += f" {tag['pan']:+.0f}°"
    extra = {"now": " NOW", "held": " HELD", "poured": " poured", "unused": " (not needed)"}.get(tag["role"], "")
    guessed = " (guessed)" if tag["guessed"] else ""
    colour = GREY if tag["role"] in ("poured", "unused") else CUP_COLOURS.get(tag["what"], GREY)
    far = "" if tag.get("reach_cm") is None else f" {tag['reach_cm']:.0f}cm"
    return f"{tag['k'] + 1} {name}{guessed}{far}{extra}", colour


def _tag_label(img, text: str, x: int, y: int, colour, used: list, scale: float = 0.45, step: int = 20) -> None:
    """A cup's label where it does not cover another one already drawn (used: their rectangles): moved a row
    further out (step: up, or down when negative) until it is clear."""
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = max(2, min(x, img.shape[1] - w - 4))
    for _ in range(6):
        box = (x - 2, y - h - 4, x + w + 2, y + 3)
        if not any(box[0] < u[2] and u[0] < box[2] and box[1] < u[3] and u[1] < box[3] for u in used):
            break
        y -= step
    used.append((x - 2, y - h - 4, x + w + 2, y + 3))
    _label(img, text, x, y, colour, scale)


def _which_cup(pan: float, tags: list[dict], tolerance: float) -> dict | None:
    """The surveyed cup standing in the direction `pan`, if one is near enough."""
    near = min(tags, key=lambda t: abs(t["pan"] - pan), default=None)
    return near if near is not None and abs(near["pan"] - pan) <= tolerance else None


def _label(img, text: str, x: int, y: int, colour=WHITE, scale: float = 0.5) -> None:
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = max(2, min(x, img.shape[1] - w - 4))
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 3), BLACK, -1)
    cv2.putText(img, text, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)


def _bar(img, name: str, value: float, threshold: float, row: int) -> None:
    """A labelled 0..1 gauge with its decision threshold marked."""
    x, y, w = 10, img.shape[0] - 18 - 26 * row, 220
    cv2.rectangle(img, (x, y), (x + w, y + 14), BLACK, -1)
    cv2.rectangle(img, (x, y), (x + int(w * min(max(value, 0), 1)), y + 14), GREEN if value >= threshold else GREY, -1)
    cv2.line(img, (x + int(w * threshold), y - 3), (x + int(w * threshold), y + 17), YELLOW, 2)
    _label(img, f"{name} {value:.2f}", x + w + 8, y + 12)


def _shrink(frame: np.ndarray) -> tuple[np.ndarray, float]:
    scale = STREAM_WIDTH / frame.shape[1]
    return cv2.resize(frame, (STREAM_WIDTH, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA), scale


def no_signal(name: str, error: str | None) -> np.ndarray:
    img = np.zeros((450, STREAM_WIDTH, 3), np.uint8)
    _label(img, f"{name} camera: {error or 'waiting for frames'}"[:95], 20, 225, RED, 0.5)
    return img


def draw_base(frame: np.ndarray, brain) -> np.ndarray:
    img, scale = _shrink(frame)
    height, width = img.shape[:2]

    def column(pan: float) -> int:  # where a pan angle is in this picture: the camera turns with the arm
        return int(vision.column_for(brain.bearing_for(pan), width, brain.cfg.cameras.base.hfov_deg))

    if brain.state == "GRASP":
        _label(img, "face tracking paused while grasping (the CPU is for ACT)", 10, 22, GREY)

    request = brain.request
    others = {p.id for p in request.others}
    for face in brain.faces.visible(1.0):
        x, y, w, h = (int(v * scale) for v in face.box)
        role, colour = "", GREY
        if request.requester and face.id == request.requester.id:
            role, colour = "REQUESTER", GREEN
        elif face.id in others:
            role, colour = "OTHER", BLUE
        elif brain.view.get("speaker") == face.id:
            role, colour = "speaking?", GREEN
        target = request.target is not None and face.id == request.target.id
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, 2)
        if target:
            cv2.rectangle(img, (x - 5, y - 5), (x + w + 5, y + h + 5), YELLOW, 2)
        _label(img, f"#{face.id} {role}{' = TARGET' if target else ''} pan {face.pan:+.0f}", x, y - 8, colour)
        cv2.rectangle(img, (x, y + h + 4), (x + int(w * min(1.0, face.mouth * 8)), y + h + 10), colour, -1)
        _label(img, "mouth", x + w + 6, y + h + 12, colour, 0.4)

    if (voice := brain.view.get("voice")) is not None:
        cv2.line(img, (column(voice), 0), (column(voice), height), MAGENTA, 2)
        _label(img, f"voice pan {voice:+.0f}", column(voice) + 6, height - 30, MAGENTA)
    if request.target is not None and brain.state in ("CHECK", "GRASP", "VERIFY", "HANDOFF"):
        x = column(request.target.pan)
        cv2.drawMarker(img, (x, height - 60), YELLOW, cv2.MARKER_TRIANGLE_DOWN, 22, 2)
        _label(img, f"hand-off target pan {request.target.pan:+.0f}", x + 14, height - 56, YELLOW)
    used = []
    for tag in brain.cup_tags():   # the cups, along the bottom, in the direction each stands
        x = column(tag["pan"])
        if 0 <= x < width:
            text, colour = _cup_text(tag)
            cv2.drawMarker(img, (x, height - 84), colour, cv2.MARKER_DIAMOND, 14, 2)
            _tag_label(img, text, x + 10, height - 80, colour, used)
    seen = brain.base_seen   # the base camera's last distance measurement (Carry, /api/base_distance)
    if seen is not None and time.monotonic() - seen["t"] < 15:
        k = width / seen["size"][0]
        for box in seen["boxes"]:
            if box != seen["box"]:
                bx1, by1, bx2, by2 = (int(v * k) for v in box)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), GREY, 1)
        if seen["box"] is not None:
            x1, y1, x2, y2 = (int(v * k) for v in seen["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW, 2)
            cv2.line(img, (x1, y1 + 4), (x2, y1 + 4), YELLOW, 3)   # its width: what the distance comes from
            far = "?" if seen["reach"] is None else f"{seen['reach'] * 100:.0f} cm"
            note = "" if brain.cfg.cups.base_distance.calibrated else " (uncalibrated)"
            _label(img, f"{seen['width']:.3f} wide: {far}{note}", x1, y1 - 10, YELLOW, 0.45)
        else:
            _label(img, "distance: no cup on the table where the arm points", 10, 44, YELLOW, 0.45)
    # Where the arm points, in this camera's terms.
    aim = column(brain.arm.pos["shoulder_pan"])
    cv2.drawMarker(img, (aim, height - 12), ORANGE, cv2.MARKER_TRIANGLE_UP, 20, 2)
    _label(img, "arm", aim + 14, height - 6, ORANGE, 0.45)
    return img


def _cube_track(img, track) -> None:
    """The Lab's live cube tracking: the newest detection, and the cube's average centre over the last 10
    frames (red) and the last 100 (purple)."""
    height, width = img.shape[:2]
    if track.box is not None:
        x1, y1, x2, y2 = (int(v * s) for v, s in zip(track.box, (width, height, width, height)))
        cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW, 2)
        _label(img, f"yogurt {track.score:.2f}", x1, y1 - 8, YELLOW)
    for n, colour in ((100, PURPLE), (10, RED)):   # the short average on top
        if (centre := track.average(n)) is not None:
            point = (int(centre[0] * width), int(centre[1] * height))
            cv2.circle(img, point, 9, BLACK, -1)
            cv2.circle(img, point, 7, colour, -1)
    seen = sum(p is not None for p in track.frames)
    _label(img, f"cube tracking {track.fps:.0f} fps ({track.detect_ms:.0f} ms a detection), seen in {seen}/"
                f"{len(track.frames)} frames", 10, 22, WHITE, 0.45)
    cv2.circle(img, (16, 40), 6, RED, -1)
    _label(img, "last 10 frames", 28, 45, RED, 0.45)
    cv2.circle(img, (150, 40), 6, PURPLE, -1)
    _label(img, "last 100 frames", 162, 45, PURPLE, 0.45)


def draw_wrist(frame: np.ndarray, brain, track: bool = False) -> np.ndarray:
    img, scale = _shrink(frame)
    height, width = img.shape[:2]
    view = brain.view
    if track:
        _cube_track(img, brain.cube_track)
    cv2.line(img, (width // 2, 0), (width // 2, height), GREY, 1)
    tags = brain.cup_tags()
    level = bool(tags) and brain.camera_like_survey()
    hfov, sign = brain.cfg.cameras.wrist.hfov_deg, brain.cfg.check.pan_sign
    gaps = [b["pan"] - a["pan"] for a, b in zip(tags, tags[1:], strict=False)]
    tolerance = max(brain.cfg.cups.same_cup_deg, min(map(abs, gaps), default=0) / 2)
    named, used = set(), []
    for i, (box, score, label) in enumerate(view.get("detections", [])):
        x1, y1, x2, y2 = (int(v * scale) for v in box)
        colour, text = (YELLOW if i == 0 else GREY), f"{label} {score:.2f}"
        tag = None
        if level and view.get("detected_pan") is not None and view.get("width"):
            bearing = brain.wrist_lens.bearing((box[0] + box[2]) / 2, view["width"])
            tag = _which_cup(view["detected_pan"] + sign * bearing, tags, tolerance)
        elif i == 0 and brain.state == "GRASP":   # the grasp follows the box nearest the middle: the cup it is after
            tag = next((t for t in tags if t["role"] == "now"), None)
        if tag is not None:
            named.add(tag["k"])
            text, colour = _cup_text(tag)
            text += f" {score:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3 if tag is not None and tag["role"] == "now" else 2)
        _tag_label(img, text, x1, y1 - 8, colour, used, 0.5)
        if i == 0 and brain.state == "CHECK":
            centre = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.arrowedLine(img, centre, (width // 2, centre[1]), ORANGE, 2, tipLength=0.15)
    if level:   # surveyed cups without a box in this picture: a marker along the top edge where each stands
        for tag in tags:
            if tag["k"] in named or tag["role"] == "held":
                continue
            bearing = sign * (tag["pan"] - brain.arm.pos["shoulder_pan"])
            if abs(bearing) < hfov / 2:
                x = int(brain.wrist_lens.column(bearing, width))
                text, colour = _cup_text(tag)
                cv2.drawMarker(img, (x, 12), colour, cv2.MARKER_TRIANGLE_DOWN, 16, 2)
                _tag_label(img, text, x - 20, 38, colour, used, step=-20)
    if brain.state in WRIST_FACE_STATES:   # faces on the wrist camera (by pixel), named after the base camera's
        target = brain.request.target.id if brain.request.target is not None else None
        for face in brain.wrist_faces.visible():
            x, y, w, h = (int(v * scale) for v in face.box)
            colour = YELLOW if face.base_id is not None and face.base_id == target else MAGENTA
            name = f"= #{face.base_id}" if face.base_id is not None else "unknown"
            ranked = " ".join(f"#{i} {a:.2f}" for i, a in face.candidates) or "no look yet"
            note = "" if face.quality == "ok" else f" [{face.quality}]"
            cv2.rectangle(img, (x, y), (x + w, y + h), colour, 2)
            _label(img, f"wrist face {face.id} {name}{' TARGET' if colour == YELLOW else ''}{note}", x, y - 24,
                   colour)
            _label(img, ranked, x, y - 8, colour, 0.4)
        d, lk = brain.wrist_faces.detect, brain.wrist_faces.look
        _label(img, f"faces: {d.per_s:.0f}/s, YuNet {d.ms:.0f} ms, SFace {lk.ms:.0f} ms", 8, height - 36, MAGENTA,
               0.45)
    if brain.state in ("VERIFY", "CARRY", "POUR", "SAFE_STOP"):   # the lip Pour watches for the flow (pour.flow.box)
        x1, y1, x2, y2 = pourflow.flow_box_pixels(width, height, brain.cfg.pour.flow.box)
        flowing = (f := view.get("flow")) is not None and f["score"] >= f["threshold"]
        cv2.rectangle(img, (x1, y1), (x2, y2), CUP_COLOURS["coffee"] if not flowing else GREEN, 2)
        _label(img, "flow box" + (f" {f['score']:.2f}" if f else ""), x1 + 4, y2 - 6, WHITE, 0.45)
    if brain.state in ("VERIFY", "HANDOFF", "SAFE_STOP"):  # the square the verify and hand-off models look at
        x1, y1, x2, y2 = vision.gripper_box_pixels(width, height, brain.cfg.gripper_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), WHITE, 2)
        _label(img, "gripper box", x1 + 4, y1 + 16, WHITE, 0.45)
    row = 0
    if "held_p" in view:
        _bar(img, "P(held)", view["held_p"], brain.cfg.verify.threshold, row)
        row += 1
    if "flow" in view:
        _bar(img, "lip changed", view["flow"]["score"], view["flow"]["threshold"], row)
        row += 1
    if "grab_p" in view:
        _bar(img, "P(grabbed)", view["grab_p"], brain.cfg.handoff.threshold, row)
        row += 1
    if "wake_p" in view and brain.wake is not None:
        _bar(img, "wake word", view["wake_p"], brain.wake.threshold, row)
    if "countdown" in view:
        _label(img, f"give up in {view['countdown']:.0f} s", width - 150, height - 14, YELLOW, 0.55)
    if brain.capture.folder is not None:
        cv2.circle(img, (width - 20, 20), 8, RED, -1)
        _label(img, f"saving images: {brain.capture.saved}", width - 210, 25, RED)
    return img
