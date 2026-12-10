"""Drawing on the two video feeds, so a person watching can see what the robot sees and why it moves.

Base camera:  every face with its role (REQUESTER / OTHER / TARGET) and mouth movement, the direction
              the microphones hear the voice from, and where the arm is pointing.
Wrist camera: yogurt detections, how far the cup is from the centre line, and the live answers of the
              grasp-verification and hand-off models; in a scripted or hybrid grasp, where the cube has to end up
              (between the jaws) for the gripper to close, and the line below which the jaws hide it; in Verify,
              Handoff and Safe Stop, the gripper box, the square of the picture both of those models look at
              (gripper_box).

The state and its 'why' sentence are not drawn here: the pages show them as text next to the feeds,
where they stay sharp (OpenCV's font blurs once the JPEG is scaled in the browser).
"""

import cv2
import numpy as np

from . import vision
from .fsm import WRIST_FACE_STATES

STREAM_WIDTH = 800
# The web pages' palette (Tailwind colours), in OpenCV's BGR order.
WHITE, GREY, BLACK = (255, 255, 255), (175, 163, 156), (0, 0, 0)
GREEN, BLUE, YELLOW = (94, 197, 34), (246, 130, 59), (11, 158, 245)
MAGENTA, ORANGE, RED = (239, 70, 217), (22, 115, 249), (68, 68, 239)
PURPLE = (247, 85, 168)
FONT = cv2.FONT_HERSHEY_SIMPLEX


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
    for i, (box, score, label) in enumerate(view.get("detections", [])):
        x1, y1, x2, y2 = (int(v * scale) for v in box)
        colour = YELLOW if i == 0 else GREY
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        _label(img, f"{label} {score:.2f}", x1, y1 - 8, colour)
        if i == 0 and brain.state == "CHECK":
            centre = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.arrowedLine(img, centre, (width // 2, centre[1]), ORANGE, 2, tipLength=0.15)
    if (jaws := view.get("jaws_y")) is not None:   # scripted approach: a cube lost below this line is between the jaws
        y = int(jaws * height)
        for x in range(0, width, 16):
            cv2.line(img, (x, y), (min(x + 8, width), y), ORANGE, 1)
        _label(img, "behind the jaws below here", 8, y - 6, ORANGE, 0.45)
    if (target := view.get("target")) is not None:  # scripted/hybrid grasp: the arm moves until the cube fills this
        x, y, half = int(target[0] * width), int(target[1] * height), int(target[2] * height / 2)
        cv2.rectangle(img, (x - half, y - half), (x + half, y + half), GREEN, 1)
        cv2.drawMarker(img, (x, y), GREEN, cv2.MARKER_CROSS, 16, 2)
        # The box the cube's box must fit in before the gripper closes: its centre and size within the tolerance.
        tol = target[3] if len(target) > 3 else 0.0
        ox, oy = int(tol * width + (target[2] + tol) * height / 2), int(tol * height + (target[2] + tol) * height / 2)
        cv2.rectangle(img, (x - ox, y - oy), (x + ox, y + oy), GREEN, 2)
        _label(img, "the cube fits in here, then the gripper closes", x - ox, y - oy - 8, GREEN, 0.45)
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
    if brain.state in ("VERIFY", "HANDOFF", "SAFE_STOP"):  # the square the verify and hand-off models look at
        x1, y1, x2, y2 = vision.gripper_box_pixels(width, height, brain.cfg.gripper_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), WHITE, 2)
        _label(img, "gripper box", x1 + 4, y1 + 16, WHITE, 0.45)
    row = 0
    if "held_p" in view:
        _bar(img, "P(held)", view["held_p"], brain.cfg.verify.threshold, row)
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
