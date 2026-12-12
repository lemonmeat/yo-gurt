"""The state machine. Making a drink:

  Idle -> Listen -> Parse -> [Ask: which cup holds what?] -> Survey (find every cup, make the recipe plan)
  -> for each ingredient: Check (that cup) -> Grasp -> Verify -> Carry (over the target cup) -> Pour -> Put back
  -> Check (the target cup) -> Grasp -> Verify -> Handoff -> Return

plus Safe Stop (freeze, servos powered) and Killed (everything disconnected). From the end of a grasp until the cup
is let go, the arm keeps it upright (Arm.lock_pitch, Arm.lock_roll); only Pour turns wrist_roll, to tip it.
Without a recipe plan (a Lab recording session, the autopilot), Check sweeps for any cup and Verify / Handoff /
Put back work as they did for the yogurt.

Each state is one coroutine that returns the name of the next state. The UI can force any state
(go) or stand in for a model that is not trained yet (signal): "wake", "command", "found",
"grasped", "held", "grabbed". `detail` always says, in words, what the robot is doing and why;
`view` holds the numbers the video overlays draw.

A Lab recording session (lab.Session) reuses Grasp, which records the leader arm's demonstration
(_demonstrate). Each episode starts wherever the arm is, or, with the session's "from_survey" setting,
with Check first (survey pose, find and centre the cup), as the robot's own grasp does. The session stays
open only while the robot is in Check, Grasp or Safe Stop (paused); entering any other state closes it.
"""

import asyncio
import json
import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import audio, basedist, config, dart, infer, kinematics, lab, pourflow, vision
from .arm import BODY, Arm, ArmError
from .autopilot import AttemptRecorder, Autopilot, free_mb, place_roll
from .collect import ImageCapture
from .cupmap import CupMap
from .grasp import HeldRule, white_fraction
from .parse import Command, Layout, Plan, amounts, models_for, parse_command, parse_layout, plan_recipe
from .talk import Talker, addressed

log = logging.getLogger("yogurt.fsm")
LENS_FILE = "models/wrist_lens.json"                  # the wrist camera's lens, measured (vision.Lens)
LENS_SAMPLES = "models/wrist_lens_samples.jsonl"      # every picture it was measured from: (u, true bearing)


def reach_words(reach: float | None) -> str:
    return "distance not measured" if reach is None else f"{reach * 100:.0f} cm out"


def central(found: list, width: int) -> list:
    """Detections, the one nearest the picture's centre line first."""
    return sorted(found, key=lambda d: abs(d.centre[0] - width / 2))


def policy_name(folder: str) -> str:
    """A grasp policy folder as the UI shows it: models/act_survey/040000/pretrained_model -> act_survey/040000."""
    name = str(folder).strip("/").removeprefix("models/")
    return name.removesuffix("/pretrained_model") or name


SCRIPTED = {"scripted-cup": "the scripted cup grasp (straight in)"}   # no model

STATES = ["IDLE", "LISTEN", "PARSE", "ASK", "SURVEY", "CHECK", "GRASP", "VERIFY", "CARRY", "POUR", "PUT_BACK",
          "HANDOFF", "RETURN", "PLACE", "RECOVER", "SAFE_STOP", "KILLED"]
SESSION_STATES = ("CHECK", "GRASP", "SAFE_STOP")  # a recording session survives only these
# States that use faces, in which the wrist camera looks for them too (Check, Grasp, Verify: it watches the cup).
WRIST_FACE_STATES = ("IDLE", "LISTEN", "PARSE", "ASK", "HANDOFF")
YOGURT_LABELS = ["yogurt", "cup", "bowl"]  # "yogurt" from our fine-tuned detector, the others from COCO


class CupNotHeld(Exception):
    """Carry found the jaws empty once up at carry height (Brain._cup_still_held)."""


@dataclass
class Person:
    id: int | None      # face-tracker id, None if only a direction is known
    pan: float          # shoulder_pan angle that points the arm at them


ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]


def where_words(k: int, count: int) -> str:
    """Where cup k (from the left) of count stands, as the robot says it: "on the left", "in the middle", ..."""
    if count == 1:
        return "on the table"
    if k == 0:
        return "on the left"
    if k == count - 1:
        return "on the right"
    if count % 2 and k == count // 2:
        return "in the middle"
    return f"{ORDINALS[k] if k < len(ORDINALS) else f'number {k + 1}'} from the left"


@dataclass
class Scene:
    """The cups on the table, kept from one drink to the next (until the layout is forgotten)."""

    layout: Layout | None = None        # what was said about which cup holds what
    pans: list[float] = field(default_factory=list)   # where each cup stands, left to right (Survey)
    cups: list[str] = field(default_factory=list)     # what each holds, left to right (layout placed on pans)
    base_reaches: dict[int, float] = field(default_factory=dict)   # how far out a cup stands, by the base camera
                                                                   # (Carry measures the target cup): cup -> m
    base_pans: dict[int, float] = field(default_factory=dict)      # and its pan, by the base camera: cup -> degrees


@dataclass
class Request:
    """Everything remembered about the request in progress. Reset every time Idle is entered."""

    wake_at: float = 0.0
    audio: tuple[float, float] | None = None    # when the command was spoken
    heard: str | None = None                    # the command as text
    command: Command | None = None
    requester: Person | None = None
    others: list[Person] = field(default_factory=list)
    target: Person | None = None
    target_role: str = ""                       # "requester" or "other"
    yogurt_pan: float | None = None             # where the cup was found
    grasp_pose: dict | None = None              # arm pose when the gripper closed: where to put it back
    attempts: int = 0                           # grasp attempts so far
    autopilot: bool = False                     # started by the autopilot: ends in Idle once the autopilot stops
    centre_failures: int = 0
    # Making a drink
    want: dict[str, str] | None = None          # how much of each ingredient (parse.amounts)
    layout_text: str | None = None              # a sentence about the cups, to be read by Ask
    asks: int = 0                               # times the robot asked which cup holds what
    plan: Plan | None = None
    step: int = 0                               # the pour in progress (plan.pours); len(plan.pours): the target cup
    done: list[str] = field(default_factory=list)   # ingredients poured: never poured twice, even after a retry
    pitch0: float | None = None                 # the held cup's pitch and roll at the end of its grasp: upright
    roll0: float | None = None
    resurveys: int = 0
    carried: int | None = None                  # the pour (step) whose cup Carry has brought over the target cup

    def cup(self) -> int | None:
        """The cup to grasp now (position from the left), or None without a plan."""
        if self.plan is None:
            return None
        return self.plan.pours[self.step][2] if self.step < len(self.plan.pours) else self.plan.target


class Brain:
    def __init__(self, cfg, arm: Arm, mic: audio.Mic, wrist, base):
        self.cfg, self.arm, self.mic, self.wrist, self.base = cfg, arm, mic, wrist, base
        self.faces = vision.FaceTracker(cfg.cameras.base.hfov_deg, cfg.base_camera.forget_s, cfg.base_camera.same_face)
        self.wrist_lens = vision.Lens.load(LENS_FILE, cfg.cameras.wrist.hfov_deg)
        self.wrist_faces = vision.PixelFaceTracker(cfg.wrist_faces)   # by pixel, in WRIST_FACE_STATES
        self.base_face_perf = vision.Perf()   # the base camera's face tracking, timed alongside the wrist's
        self.asr = audio.Transcriber(cfg)
        self.talker = Talker(cfg, mic)   # spoken replies (talk.py), loaded in the background
        self.session = lab.Session(cfg)
        self.capture = ImageCapture()
        self.state = "SAFE_STOP"
        self.detail = "Started. The arm is holding still - press Idle to begin."
        self.entered = time.monotonic()
        self.events: deque = deque(maxlen=200)
        self.request = Request()
        self.scene = Scene()
        self.view: dict = {}
        self.base_seen: dict | None = None   # the base camera's last distance measurement, for its video overlay
        self.signals: dict = {}
        self.models: dict = {}          # name -> "ready" | "missing ..." | "error ..."
        self._task: asyncio.Future | None = None
        self._forced: str | None = None
        self._why = ""
        self._gripper_closed = False
        self.slm_status = "loading…"
        self.language_models = {step: models_for(cfg.slm, step) for step in ("order", "layout")}
        self._slm_answered: dict[str, str] = {}   # step -> the model that last answered it
        self.cube_track = vision.CubeTrack(100)   # the Lab's live cube tracking (_track_cube)
        self.tracking = 0                         # how many tracked wrist feeds are open
        self.switching_policy = False
        self.switching_detector = False   # use_detector is loading one
        self.autopilot = Autopilot()               # unattended grasp-and-place cycles (autopilot.py)
        self._recoveries = 0   # RECOVERs since the last successful attempt (the autopilot stops after 3)
        self.recorder: AttemptRecorder | None = None   # the grasp attempt being recorded, until Verify judges it
        self._held_rule_fired = False
        self._act_driving = False    # the ACT policy is sending the arm's targets (and records its own steps)
        self._cooling = False
        self._detected_stamp = 0.0   # the wrist frame _detect last looked at: each frame is looked at once
        self.load_models()
        threading.Thread(target=self._warm_up_language_model, name="slm-warm-up", daemon=True).start()

    def _warm_up_language_model(self) -> None:
        """Ask each step's models one question now, so the first real command does not wait for a local model to
        load, and a missing key or used-up credit shows on the main page before anyone orders."""
        warmed: dict[tuple, str] = {}
        try:
            for step, models in self.language_models.items():
                if tuple(models) not in warmed:
                    slow = [replace(m, timeout_s=max(m.timeout_s, 180)) for m in models]   # a local one loads first
                    warmed[tuple(models)] = parse_command("make me a latte", slow, list(self.cfg.menu)).model
                self._slm_answered_by(step, warmed[tuple(models)])
        except RuntimeError as e:
            self.slm_status = str(e)

    def _slm_answered_by(self, step: str, model: str) -> None:
        """Show on the main page which model answers each step ("": the word rules did, nothing changes)."""
        if model:
            self._slm_answered[step] = model
        names = set(self._slm_answered.values())
        self.slm_status = (f"ready ({names.pop()})" if len(names) == 1 else
                           "ready (" + ", ".join(f"{s}: {m}" for s, m in self._slm_answered.items()) + ")")

    # ---- models -----------------------------------------------------------------------------

    def load_models(self) -> None:
        """(Re)load every model file that exists. A missing model just leaves its state to the operator."""
        paths = self.cfg.models

        def grasp_policy(folder):
            from .grasp import GraspPolicy
            return GraspPolicy(folder, self.cfg, detect=self._cube_box if self.detector is not None else None)

        def pour_policy(folder):
            from .grasp import GraspPolicy
            return GraspPolicy(folder, self.cfg, pour=True)

        attempt = self._load_model
        self.wake = attempt("wake_word", lambda f: audio.WakeWord(f, self.cfg.wake.threshold))
        self._load_detector()
        if self.cfg.verify.mode == "model":
            self.verifier = attempt("grasp_verify", lambda f: vision.Classifier(infer.load(f)))
        else:   # scripted verify: the cube-trained model is not loaded, let alone used
            self.verifier = None
            self.models["grasp_verify"] = "not used: scripted verify chosen (no model needed)"
        self.grab_model = attempt("handoff_grab", lambda f: vision.Classifier(infer.load(f)))
        for name, model in (("grasp_verify", self.verifier), ("handoff_grab", self.grab_model)):
            if model is not None and model.gripper_box != dict(self.cfg.gripper_box):
                trained_on = model.gripper_box or "the whole picture"
                self.models[name] = f"ready, but trained on {trained_on}, not gripper_box: retrain"
        if self.cfg.grasp.mode == "act":
            self.policy = None   # let the old policy go before the new one is loaded: the Pi has little memory
            self.policy = attempt("act_grasp", grasp_policy)
            if self.policy is not None:
                self.models["act_grasp"] = self._policy_status(paths.act_grasp)
        elif self.cfg.grasp.mode in SCRIPTED:
            self.policy = None
            self.models["act_grasp"] = f"not loaded: grasp.mode is {self.cfg.grasp.mode} (no model needed)"
        else:
            raise ValueError(f"grasp.mode is {self.cfg.grasp.mode!r}: it must be act or scripted-cup")
        self.pour_policy = None
        if self.cfg.pour.mode == "act":
            self.pour_policy = attempt("act_pour", pour_policy)
        elif self.cfg.pour.mode == "scripted":
            self.models["act_pour"] = "not loaded: pour.mode is scripted (no model needed)"
        else:
            raise ValueError(f"pour.mode is {self.cfg.pour.mode!r}: it must be act or scripted")

    def _load_model(self, name: str, build):
        """Load models[name] with build(file); its status goes in self.models[name]. A .hef the AI HAT+ 2 cannot run
        falls back to the .onnx beside it. Returns the model, or None."""
        paths = self.cfg.models
        file = config.path(paths[name])
        if file.suffix == ".hef":
            # The AI HAT+ 2 may be absent, busy or without HailoRT: then run the .onnx beside it on the CPU.
            if file.exists():
                try:
                    model = build(file)
                    self.models[name] = "ready, on the AI HAT+ 2"
                    return model
                except Exception as e:
                    log.exception("loading %s on the AI HAT+ 2", name)
                    why = f"{file.name} did not run on the AI HAT+ 2: {e}"
            else:
                why = f"no {file.name}"
            onnx = file.with_suffix(".onnx")
            if not onnx.exists():
                lead = f"error: {why}" if file.exists() else f"missing ({paths[name]})"
                self.models[name] = f"{lead}, and no {onnx.name} to fall back on"
                return None
            log.warning("%s: %s, using %s on the CPU", name, why, onnx.name)
            file, fallback = onnx, f" ({why})"
        else:
            fallback = ""
        if not file.exists():
            self.models[name] = f"missing ({paths[name]})"
            return None
        try:
            model = build(file)
            self.models[name] = f"ready, on the CPU{fallback}" if fallback else "ready"
            return model
        except Exception as e:
            log.exception("loading %s", name)
            self.models[name] = f"error: {e}{fallback}"
            return None

    def _load_detector(self) -> None:
        """(Re)load models.yogurt_detector into self.detector (None if it does not load)."""
        # The AI HAT+ 2 takes one connection at a time. Loading the new detector while the old one still holds the
        # chip broke both ("VDevice is released while the CIM is in use"): every Check then failed into Safe Stop
        # until a restart. So give the chip back first.
        if (old := getattr(self, "detector", None)) is not None and getattr(old.model, "hailo", False):
            self.detector = None
            try:
                old.model.close()
            except Exception:
                log.exception("releasing the AI HAT+ 2 before reloading the yogurt detector")
        self.detector = self._load_model("yogurt_detector",
                                         lambda f: vision.YogurtDetector(infer.load(f), self.detector_labels()))

    def detector_labels(self) -> list[str]:
        """The detector labels that count (check.labels; unset: YOGURT_LABELS). Every other box is ignored."""
        return list(self.cfg.check.get("labels") or YOGURT_LABELS)

    def detectors(self) -> dict:
        """The yogurt detector choices for the UI: every .hef (AI HAT+ 2) or .onnx (CPU) under models/ whose
        sidecar .json names a yogurt label (a detector exported by yogurt.train.detector), newest first; and which
        one is in use (models.yogurt_detector)."""
        found = []
        for file in (config.ROOT / "models").rglob("*"):
            if file.suffix not in (".hef", ".onnx") or not file.is_file():
                continue
            try:
                names = json.loads(file.with_suffix(".json").read_text()).get("names")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(names, str):   # Ultralytics' label map as text
                labels = [label for label in self.detector_labels() if repr(label) in names]
            else:
                labels = list(names.values()) if isinstance(names, dict) else list(names or [])
            if not set(labels) & set(self.detector_labels()):
                continue
            changed = file.stat().st_mtime
            folder = str(file.relative_to(config.ROOT))
            where = "AI HAT+ 2" if file.suffix == ".hef" else "CPU"
            found.append((changed, {"id": folder, "name": f"{folder.removeprefix('models/')} "
                                    f"({time.strftime('%b %d %H:%M', time.localtime(changed))}, {where})"}))
        found = [d for _, d in sorted(found, key=lambda p: -p[0])]
        current = self.cfg.models.yogurt_detector
        current = next((d["id"] for d in found if config.path(d["id"]) == config.path(current)), current)
        return {"detectors": found, "current": current, "switching": self.switching_detector,
                "status": self.models.get("yogurt_detector", "")}

    def use_detector(self, choice: str) -> None:
        """Find the yogurt with this detector file (an id from detectors()) from now on, until a restart. Blocks
        while it loads: call it from a thread. Only in Idle or Safe Stop. If it does not load, the previous one is
        loaded again and the error raised."""
        if self.state not in ("IDLE", "SAFE_STOP"):
            raise RuntimeError("choose the yogurt detector in Idle or Safe Stop")
        if self.switching_detector:
            raise RuntimeError("a yogurt detector is already loading")
        if choice not in {d["id"] for d in self.detectors()["detectors"]}:
            raise ValueError(f"unknown yogurt detector {choice!r}")
        self.switching_detector = True
        previous = self.cfg.models.yogurt_detector
        try:
            self.cfg.models["yogurt_detector"] = choice
            self.models["yogurt_detector"] = f"loading {choice}…"
            self._load_detector()
            if self.detector is None:
                why = self.models["yogurt_detector"]
                self.cfg.models["yogurt_detector"] = previous
                self._load_detector()
                raise RuntimeError(f"{choice} did not load ({why}): still using {previous}")
            self.say(f"yogurt detector is now {choice} ({self.models['yogurt_detector']})")
        finally:
            self.switching_detector = False

    def _policy_status(self, folder: str) -> str:
        return f"ready: {policy_name(folder)}"

    def grasp_policies(self) -> dict:
        """The grasp choices for the UI: the scripted cup grasp and every ACT policy folder under models/ (one with
        LeRobot's config.json of type act); and which one is in use."""
        found = []
        for file in sorted(config.path("models").rglob("config.json")):
            try:
                spec = json.loads(file.read_text())
            except (OSError, ValueError):
                continue
            if spec.get("type") != "act":
                continue
            folder = str(file.parent.relative_to(config.ROOT))
            cameras = [k.rsplit(".", 1)[-1] for k, v in spec.get("input_features", {}).items()
                       if v.get("type") == "VISUAL"]
            found.append({"id": folder, "name": policy_name(folder), "cameras": cameras})
        mode = self.cfg.grasp.mode
        current = mode if mode in SCRIPTED else str(config.path(self.cfg.models.act_grasp).relative_to(config.ROOT))
        return {"policies": [{"id": "scripted-cup", "name": "Scripted cup (straight in, no model)",
                              "cameras": ["wrist"]}, *found],
                "current": current, "switching": self.switching_policy}

    def verify_modes(self) -> dict:
        """The Verify choices for the UI: the scripted check (no model) or the trained grasp_verify model."""
        return {"options": [{"id": "scripted", "name": "Scripted verify (gripper box white, no model)"},
                            {"id": "model", "name": "Trained verify model (trained on a cube)"}],
                "current": self.cfg.verify.mode, "status": self.models.get("grasp_verify", "")}

    def use_verify_mode(self, choice: str) -> None:
        """Verify with the scripted check or the model from now on. Blocks while the model loads: call it from a
        thread. Only in Idle or Safe Stop."""
        if self.state not in ("IDLE", "SAFE_STOP"):
            raise RuntimeError("choose the verify method in Idle or Safe Stop")
        if choice not in ("scripted", "model"):
            raise ValueError(f"unknown verify method {choice!r}")
        self.cfg.verify["mode"] = choice
        if choice == "scripted":
            self.verifier = None
            self.models["grasp_verify"] = "not used: scripted verify chosen (no model needed)"
        else:
            self.verifier = self._load_model("grasp_verify", lambda f: vision.Classifier(infer.load(f)))
            if self.verifier is not None and self.verifier.gripper_box != dict(self.cfg.gripper_box):
                trained_on = self.verifier.gripper_box or "the whole picture"
                self.models["grasp_verify"] = f"ready, but trained on {trained_on}, not gripper_box: retrain"
        self.say(f"verify is now the {'scripted check' if choice == 'scripted' else 'trained model'}")

    def use_grasp_policy(self, choice: str) -> None:
        """Grasp with this policy folder or "scripted-cup" from now on (an id from grasp_policies). Blocks while the policy loads (a few seconds): call it
        from a thread. Only in Idle or Safe Stop, never mid-grasp."""
        if self.state not in ("IDLE", "SAFE_STOP"):
            raise RuntimeError("choose the grasp model in Idle or Safe Stop")
        if self.switching_policy:
            raise RuntimeError("a grasp model is already loading")
        known = {p["id"] for p in self.grasp_policies()["policies"]}
        if choice not in known:
            raise ValueError(f"unknown grasp model {choice!r}")
        self.switching_policy = True
        try:
            if choice in SCRIPTED:
                self.cfg.grasp["mode"] = choice
                self.policy = None
                self.models["act_grasp"] = f"not loaded: grasp.mode is {choice} (no model needed)"
            else:
                folder = choice
                same = (self.policy is not None and self.cfg.grasp.mode == "act"
                        and config.path(folder) == config.path(self.cfg.models.act_grasp))
                self.cfg.grasp["mode"] = "act"
                self.cfg.models["act_grasp"] = folder
                if not same:   # the policy already loaded: no reload
                    self.models["act_grasp"] = f"loading {policy_name(folder)}…"
                    from .grasp import GraspPolicy
                    self.policy = None
                    try:
                        self.policy = GraspPolicy(config.path(folder), self.cfg,
                                                  detect=self._cube_box if self.detector is not None else None)
                    except Exception as e:
                        log.exception("loading grasp policy %s", folder)
                        self.models["act_grasp"] = f"error loading {policy_name(folder)}: {e}"
                        raise
                self.models["act_grasp"] = self._policy_status(folder)
            self.say("grasp model is now " + (SCRIPTED.get(choice) or policy_name(choice)))
        finally:
            self.switching_policy = False

    # ---- cup tags: which cup is which, for the camera overlays and the page ---------------------

    HELD_STATES = ("VERIFY", "CARRY", "POUR", "PUT_BACK", "HANDOFF")

    def cup_tags(self) -> list[dict]:
        """Every cup Survey found, left to right: where it stands (pan), what it holds (the layout, with the target
        cup filled in by the plan) and what the drink in progress does with it: "now" (the cup being found or
        grasped), "held" (in the gripper), "poured" (its ingredient is in), "unused" (the drink needs none of it)."""
        scene, request = self.scene, self.request
        plan, now = request.plan, request.cup()
        tags = []
        for k, pan in enumerate(scene.pans):
            what = scene.cups[k] if k < len(scene.cups) else "unknown"
            role, guessed = "", False
            if plan is not None:
                if k == plan.target:
                    guessed, what = what != "target", "target"
                if k == now and self.state in ("CHECK", "GRASP") + self.HELD_STATES:
                    role = "held" if self.state in self.HELD_STATES else "now"
                elif what in request.done:
                    role = "poured"
                elif what != "target" and what not in {i for i, _, _ in plan.pours}:
                    role = "unused"
            reach = scene.base_reaches.get(k)
            tags.append({"k": k, "pan": round(pan, 1), "what": what, "role": role, "guessed": guessed,
                         "where": where_words(k, len(scene.pans)),
                         "reach_cm": None if reach is None else round(reach * 100, 1)})
        return tags

    def camera_like_survey(self) -> bool:
        """The wrist camera is upright and tilted about as in Survey, so a pan angle is a column of its picture
        (rolled or pointing far down, as when pouring or grasping, it is not)."""
        survey = self.cfg.poses.survey
        return (abs(self.arm.pos["wrist_roll"] - survey.wrist_roll) < 20
                and abs(self.arm.pitch() - sum(survey[j] for j in ("shoulder_lift", "elbow_flex", "wrist_flex"))) < 25)

    # ---- plumbing ---------------------------------------------------------------------------

    def say(self, message: str) -> None:
        """A decision worth keeping: shown as the current detail and added to the event log."""
        self.detail = message
        self.events.appendleft({"time": time.strftime("%H:%M:%S"), "state": self.state, "message": message})
        log.info("[%s] %s", self.state, message)

    def talk(self, line: str, **fields) -> None:
        """Say one of talk.lines aloud, without waiting, and note it in the event log (also when there is no voice)."""
        text = self.cfg.talk.lines[line].format(**fields)
        heard = f"says “{text}”" if self.talker.piper is not None \
            else f"would say “{text}” (voice {self.talker.status})"
        self.events.appendleft({"time": time.strftime("%H:%M:%S"), "state": self.state, "message": heard})
        log.info("[%s] %s", self.state, heard)
        self.talker.speak(text)

    IDLE_ONLY = ("look_cup", "calibrate_lens")   # they move the arm: pressed in any other state, they are dropped

    def signal(self, name: str, value=True) -> None:
        if name in self.IDLE_ONLY and self.state != "IDLE":
            self.say(f"{name.replace('_', ' ')} works only in Idle: not done")
            return
        self.signals[name] = value

    def take(self, name: str):
        return self.signals.pop(name, None)

    def go(self, state: str, why: str = "operator") -> None:
        """Force a state from the UI. Safe Stop and Kill act on the hardware at once."""
        if state not in STATES:
            raise ValueError(f"unknown state {state}")
        if state == "KILLED":
            self.disconnect(why if why != "operator" else "kill switch")
        elif state == "SAFE_STOP":
            self.arm.hold()
            if self.state == "POUR" and self.request.roll0 is not None:
                self.arm.lock_roll(self.request.roll0)   # _safe_stop turns the cup back upright ...
                if self.arm.pitch_lock is None:            # ... and level, if the pour policy had it
                    self.arm.pitch_lock = self.request.pitch0
            self.talker.stop()
        elif not self.arm.connected:
            raise ArmError("the arm is disconnected - press Reconnect first")
        if why == "operator" and (problem := self.cannot_enter(state)):
            self.say(f"not going to {state}: {problem}")
            return
        self._forced, self._why = state, why
        if self._task is not None:
            self._task.cancel()

    def cannot_enter(self, state: str) -> str | None:
        """Why the operator's jump to a drink-making stage would do something wrong now (or None: it is fine).
        Carry, Pour and Put back need a drink in progress and its cup in the gripper; Pour also needs that cup
        carried over the target cup first, so a jump never tips it out over the table."""
        request = self.request
        if state not in ("CARRY", "POUR", "PUT_BACK"):
            return None
        if request.plan is None:
            return "no drink is being made - give an order first (Survey alone only finds the cups)"
        if request.roll0 is None:
            return "no cup is in the gripper yet - Check, Grasp and Verify come first"
        if state != "PUT_BACK" and request.step >= len(request.plan.pours):
            return "everything is poured - the target cup goes to Handoff"
        if state == "POUR" and request.carried != request.step:
            return "the cup has not been carried over the target cup yet - Carry first"
        return None

    # ---- Lab recording sessions --------------------------------------------------------------

    async def start_session(self, raw: dict) -> None:
        """Start recording demonstrations: the leader arm does the grasp, from where the arm is or from Check."""
        settings = lab.settings(raw, self.cfg)
        if self.session.busy:
            raise RuntimeError("a recording session is already running")
        if lab.LOCK.locked():
            raise RuntimeError("a dataset is being changed: wait until that has finished")
        self._check_can_record()
        if settings["correct"]:
            if self.switching_policy:
                raise RuntimeError("a grasp model is still loading: wait, then start")
            if settings["kind"] == "pour" and self.pour_policy is None:
                raise RuntimeError("no pour policy to correct: set pour.mode: act and models.act_pour, then restart")
            if settings["kind"] == "grasp" and self.policy is None:
                raise RuntimeError("no grasp policy to correct: choose a grasp model on the robot page first")
        self.session.starting = True
        try:
            await asyncio.to_thread(self.session.start, settings)
        finally:
            self.session.starting = False
        try:
            self._check_can_record()  # Safe Stop, Kill or a state change while the leader was connecting
        except Exception:
            await asyncio.to_thread(self.session.close, "the robot changed state while the session was starting")
            raise
        self.request = Request()
        start = "from the survey pose" if settings["from_survey"] else "from wherever the arm is"
        how = ", the policy driving until you take over" if settings["correct"] else ""
        self.say(f"recording session: {settings['num_episodes']} episode(s) into {settings['dataset']}, "
                 f"each starting {start}{how}")
        self.go(self.episode_start(), "recording session")

    def episode_start(self) -> str:
        """The state each episode of the open recording session begins in."""
        return "CHECK" if self.session.settings.get("from_survey") else "GRASP"

    def _check_can_record(self) -> None:
        if self.state not in ("SAFE_STOP", "IDLE") or self._forced is not None:
            raise RuntimeError(f"the robot is busy ({self.state}): press SAFE STOP first")
        if not self.arm.connected:
            raise ArmError("the arm is disconnected - press Reconnect first")
        if not self.cfg.leader.port:
            raise RuntimeError(f"no leader arm configured: set leader.port in config/hardware_{self.cfg.machine}.yaml")
        if self.wrist.error:
            raise RuntimeError(f"the wrist camera is not working: {self.wrist.error}")

    async def stop_session(self, reason: str = "recording stopped by the operator") -> None:
        """End the session where it is: the arm holds (Safe Stop) and the dataset is finalised."""
        if not self.session.open:
            raise RuntimeError("no recording session is running")
        self.go("SAFE_STOP", reason)
        await asyncio.to_thread(self.session.close, reason)
        self.say(f"recording session ended: {self.session.last['saved']} episode(s) saved")

    def session_status(self) -> dict:
        return self.session.status(paused=self.state == "SAFE_STOP", switching=self._forced is not None,
                                   paused_at=self.entered)

    def connect(self) -> None:
        """Open cameras, microphone and arm. Each failure is reported, none stops the others."""
        self.wrist.open()  # camera problems show up as camera.error, which the UI displays
        self.base.open()
        for name, start in (("microphone", self.mic.open), ("arm", self.arm.connect)):
            try:
                start()
            except Exception as e:
                self.say(f"{name}: {e}")

    def disconnect(self, reason: str) -> None:
        """Kill: release the servos and let go of every device."""
        self.arm.kill(reason)
        self.talker.stop()
        self.session.close(reason)
        self.capture.stop()
        self.mic.close()
        self.wrist.close()
        self.base.close()

    async def run(self) -> None:
        watcher = asyncio.ensure_future(self._watch())
        tracker = asyncio.ensure_future(self._track_cube())
        wrist_faces = asyncio.ensure_future(self._watch_wrist_faces())
        try:
            while True:
                following, why = self.state, ""
                if self._forced is None:
                    self._task = asyncio.ensure_future(getattr(self, "_" + self.state.lower())())
                    try:
                        following = await self._task
                    except asyncio.CancelledError:
                        if self._forced is None:
                            raise  # the program is shutting down
                    except ArmError as e:
                        following, why = ("SAFE_STOP" if self.arm.connected else "KILLED"), f"arm problem: {e}"
                        # Unattended, a move that fell a few degrees short (the stretched-out arm sagging, the cube
                        # pressed on the table) is worth one careful recovery rather than a stop for the night.
                        if (self.autopilot.enabled and self.arm.connected and self.arm.torque
                                and "did not reach its target" in str(e) and self._recoveries < 3):
                            self._recoveries += 1
                            following = "RECOVER"
                    except Exception as e:
                        log.exception("state %s failed", self.state)
                        following, why = "SAFE_STOP", f"{type(e).__name__}: {e}"
                        self.arm.hold()
                if self._forced is not None:  # a state forced by the operator always wins
                    following, why, self._forced = self._forced, self._why, None
                if self.session.open and following not in SESSION_STATES:
                    self.arm.hold()
                    await asyncio.to_thread(self.session.close, f"the robot left the session for {following}")
                self.state, self.entered, self.view, self.signals = following, time.monotonic(), {}, {}
                self.say(f"entered {following}" + (f" ({why})" if why else ""))
        finally:
            watcher.cancel()
            tracker.cancel()
            wrist_faces.cancel()
            if self._task is not None:
                self._task.cancel()

    async def _track_cube(self) -> None:
        """While someone watches a tracked wrist feed (the Lab's recording view, /video/wrist?track=1), run the
        yogurt detector on every new wrist frame and keep where the cube was (self.cube_track). Nobody watching:
        nothing runs. On the AI HAT+ 2 a frame takes ~20 ms; on the CPU it falls behind and skips frames."""
        seen = 0.0
        while True:
            await asyncio.sleep(0.005)
            if not self.tracking or self.detector is None:
                if self.cube_track.frames:
                    self.cube_track.clear()   # a new viewer starts with a fresh history
                await asyncio.sleep(0.1)
                continue
            if self.wrist.stamp == seen or (frame := self.wrist.read()) is None:
                continue
            seen = self.wrist.stamp
            try:
                started = time.monotonic()
                found = await asyncio.to_thread(self.detector.detect, frame, self.cfg.check.confidence)
                self.cube_track.detect_ms = 0.9 * self.cube_track.detect_ms + 100 * (time.monotonic() - started)
            except Exception:
                log.exception("live cube tracking")
                await asyncio.sleep(1.0)
                continue
            self.cube_track.add(found, frame.shape[1], frame.shape[0])

    async def _watch(self) -> None:
        """Background perception: follow faces on the base camera, feed the image recorder.

        Faces are not looked for in Grasp: the ACT policy (or a Lab recording) needs the CPU, and nobody's
        face is needed then. Remembered faces are recognised again when Grasp ends."""
        seen_base = seen_wrist = 0.0
        while True:
            await asyncio.sleep(0.03)
            if self.state != "GRASP" and self.base.stamp != seen_base and (frame := self.base.read()) is not None:
                seen_base = self.base.stamp
                taken = seen_base - self.cfg.base_camera.latency_s
                started = time.monotonic()
                await asyncio.to_thread(self.faces.update, frame, lambda bearing, at=taken: self.to_pan(bearing, at))
                self.base_face_perf.add((time.monotonic() - started) * 1000)
            if self.wrist.stamp != seen_wrist and (frame := self.wrist.read()) is not None:
                seen_wrist = self.wrist.stamp
                self.capture.offer(frame)
            if not self.arm.connected and self.state != "KILLED" and self._forced is None:
                # the arm dropped out by itself (overheated servo, pulled cable, never connected)
                self._forced, self._why = "KILLED", self.arm.fault or "arm disconnected"
                if self._task is not None:
                    self._task.cancel()

    async def _watch_wrist_faces(self) -> None:
        """Faces on the wrist camera, kept by pixel (vision.PixelFaceTracker), on every new wrist frame in the
        states that use faces. For now they are only shown (wrist video, /api/status) and timed, with a summary
        in the log every 10 s: nothing acts on them yet."""
        seen, logged = 0.0, time.monotonic()
        while True:
            await asyncio.sleep(0.005)
            if self.state not in WRIST_FACE_STATES:
                await asyncio.sleep(0.1)
                continue
            if self.wrist.stamp == seen or (frame := self.wrist.read()) is None:
                continue
            seen = self.wrist.stamp
            try:
                await asyncio.to_thread(self.wrist_faces.update, frame, self.faces.known())
            except Exception:
                log.exception("wrist face tracking")
                await asyncio.sleep(1.0)
                continue
            if time.monotonic() - logged >= 10:
                logged = time.monotonic()
                w, b = self.wrist_faces, self.base_face_perf
                log.info("face speed in %s: wrist %.1f frames/s (YuNet %.0f ms, SFace %.0f ms per face, %d faces), "
                         "base %.1f frames/s (%.0f ms per frame)", self.state, w.detect.per_s, w.detect.ms,
                         w.look.ms, len(w.visible()), b.per_s, b.ms)

    def pose(self, name: str, pan: float | None = None, gripper: bool = True) -> dict[str, float]:
        pose = dict(self.cfg.poses[name])
        if pan is not None:
            pose["shoulder_pan"] = pan
        if not gripper:
            pose.pop("gripper")
        return pose

    def to_pan(self, bearing: float, at: float) -> float:
        """Shoulder angle that points the arm along a base-camera bearing measured at time `at`. The camera
        turns with shoulder_pan, so the same bearing means a different direction for every arm position."""
        cam = self.cfg.base_camera
        return self.arm.pan_at(at) + cam.yaw_deg + cam.pan_sign * bearing

    def bearing_for(self, pan: float) -> float:
        """Where a pan angle is in the base camera's picture now (the inverse of to_pan)."""
        cam = self.cfg.base_camera
        return (pan - self.arm.pos["shoulder_pan"] - cam.yaw_deg) * cam.pan_sign

    def voice_pan(self, since: float) -> float | None:
        """Where the voice came from since a moment in the past, as a pan angle: the median over the speech
        blocks, each placed using where the microphones (on the base camera) faced when it was heard."""
        pans = [self.to_pan(bearing, t) for t, bearing in self.mic.voices(since)]
        return float(np.median(pans)) if len(pans) >= 3 else None

    def _person_name(self, person: Person | None) -> str:
        if person is None:
            return "nobody"
        return (f"face #{person.id}" if person.id is not None else "voice") + f" at pan {person.pan:+.0f}°"

    # ---- states -----------------------------------------------------------------------------

    async def _idle(self) -> str:
        self.request = Request()
        if self.arm.carrying:
            self.say("letting the cup locks go (Idle)")
            self.arm.lock_roll(None)
            self.arm.lock_pitch(None)
        await self.arm.goto(self.pose("idle"))
        entered, hits = time.monotonic(), 0
        while True:
            if (k := self.take("look_cup")) is not None:   # a cup's name under the wrist camera was clicked
                await self._look_at_cup(int(k))
            if self.take("calibrate_lens"):
                await self._calibrate_lens()
            now = time.monotonic()
            if self.autopilot.enabled and now - entered > 1.5 and self._autopilot_ready():
                self.say(f"autopilot: attempt {self.autopilot.done + 1} of {self.autopilot.attempts}")
                self.request.autopilot = True
                return "CHECK"
            if (layout := self.take("layout")) is not None:
                self.request.layout_text = str(layout)
                return "ASK"
            typed = self.take("command")
            if self.take("wake") or typed:
                self.request.wake_at, self.request.heard = now, typed
                self.say("woken by the operator")
                return "LISTEN"
            if self.wake is None:
                self.detail = "Wake-word model not trained yet: press Wake (or type a command) to stand in for it."
            elif self.autopilot.enabled:
                pass   # _autopilot_ready keeps the detail
            elif self.mic.error:
                self.detail = f"Microphone unavailable ({self.mic.error}): press Wake or type a command."
            elif now < self.mic.deaf_until + audio.WAKE_WINDOW_S:  # the robot's own words are still in the window
                self.detail = "Talking - listening for “Yo, gurt” again once it has finished."
                hits = 0
            elif now - entered > audio.WAKE_WINDOW_S:  # never judge audio from before Idle began
                p = self.wake.score(self.mic.audio(now - audio.WAKE_WINDOW_S))
                self.view["wake_p"] = p
                self.detail = f"Listening for “Yo, gurt” (score {p:.2f}, fires at {self.wake.threshold:.2f})."
                hits = hits + 1 if p >= self.wake.threshold else 0
                if hits >= self.cfg.wake.frames:
                    self.request.wake_at = now
                    self.say(f"wake word heard (score {p:.2f})")
                    return "LISTEN"
            await asyncio.sleep(0.1)

    async def _listen(self) -> str:
        cfg, request = self.cfg.listen, self.request
        if request.wake_at < self.entered - 1.0:
            # Entered with the pipeline button, not woken (no wake word, no Wake press): listen from now on. Timed
            # from the last wake instead, it gave up at once and heard nothing (2026-12-09).
            request.wake_at, request.heard = self.entered, None
        self.talker.stop()   # somebody is talking to the robot: it stops talking (and the microphones listen again)
        voice_from = request.wake_at - audio.WAKE_WINDOW_S  # the wake phrase itself shows who is talking
        typed, speaker, voice = None, None, None
        while True:
            now = time.monotonic()
            voice = self.voice_pan(voice_from)
            speaker = self.faces.speaker(voice, voice_from, cfg.audio_sigma_deg)
            pan = speaker.pan if speaker else voice
            self.view.update(voice=voice, speaker=speaker.id if speaker else None)
            if pan is not None:  # turn towards whoever is talking, to show we are listening
                self.arm.set_target({"shoulder_pan": pan}, cfg.follow_speed_dps)
            typed = request.heard or self.take("command")
            spoken = self.mic.speech_seconds(request.wake_at)
            quiet = now - max(self.mic.last_voice, request.wake_at)
            waited = now - request.wake_at
            if typed or (spoken >= 0.3 and quiet >= cfg.end_silence_s) or waited >= cfg.max_command_s:
                break
            if spoken < 0.3 and waited >= cfg.no_speech_timeout_s:
                self.say("no command followed the wake word")
                return "IDLE"
            facing = f"facing {self._person_name(Person(speaker.id if speaker else None, pan))}" \
                if pan is not None else "nobody located yet"
            self.detail = f"Listening to the command ({spoken:.1f} s of speech so far), {facing}."
            await asyncio.sleep(0.1)

        request.heard = typed
        request.audio = (request.wake_at - cfg.pre_roll_s, time.monotonic())
        faces = self.faces.visible()
        ahead = self.to_pan(0.0, time.monotonic())  # where the camera looks now
        request.requester = Person(speaker.id, speaker.pan) if speaker else \
            Person(None, ahead if voice is None else voice)
        request.others = [Person(f.id, f.pan) for f in faces if speaker is None or f.id != speaker.id]
        how = "mouth movement + voice direction" if speaker and voice is not None else \
            "mouth movement only" if speaker else "voice direction only" if voice is not None else \
            "no face and no voice direction, assuming straight ahead"
        self.say(f"requester = {self._person_name(request.requester)} ({how}); {len(request.others)} other(s) in view")
        return "PARSE"

    async def _parse(self) -> str:
        request = self.request
        if request.heard is None and request.audio is None:
            self.say("nothing to parse: no command has been recorded")
            return "IDLE"
        request.requester = request.requester or Person(None, 0.0)
        try:
            if request.heard is None:
                self.detail = "Transcribing the command…"
                request.heard = await asyncio.to_thread(self.asr.transcribe, self.mic.audio(*request.audio))
            self.say(f"heard: “{request.heard}”")
            self.detail = f"Asking the language model what “{request.heard}” means…"
            command = await asyncio.to_thread(parse_command, request.heard, self.language_models["order"],
                                              list(self.cfg.menu))
            self._slm_answered_by("order", command.model)
        except RuntimeError as e:
            if "language model" in str(e):
                self.slm_status = str(e)
            self.say(str(e))
            self.talk("cannot_understand")
            return "IDLE"
        request.command = command
        if command.kind == "layout":
            self.say("that said which cup holds what")
            request.layout_text = request.heard
            return "ASK"
        if command.kind != "drink":
            if request.heard.strip():
                self.say("that was not an order for a drink")
                self.talk("not_a_request")
            else:
                self.say("no words were made out in the command")
                self.talk("not_heard")
            return "IDLE"
        request.want = amounts(command, self.cfg.menu)
        if command.recipient == "someone_else" and request.others:
            # "him"/"her": the other person standing closest to the speaker
            request.target = min(request.others, key=lambda p: abs(p.pan - request.requester.pan))
            request.target_role = "other"
        else:
            request.target, request.target_role = request.requester, "requester"
        note = " (asked for someone else, but nobody else is in view)" \
            if command.recipient == "someone_else" and not request.others else ""
        recipe = ", ".join(f"{level} {i}" for i, level in request.want.items() if level != "none") or "nothing"
        self.say(f"order: {command.drink} ({recipe}) for “{command.recipient_words or 'me'}” = the "
                 f"{request.target_role}, {self._person_name(request.target)}{note}")
        # Say back what was understood: what, who it is for, and when nobody else is in view, that it goes to the speaker.
        recipient, drink = addressed(command.recipient_words) or "them", self._drink_words()
        if request.target_role == "other":
            self.talk("for_other", recipient=recipient, drink=drink)
        elif command.recipient == "someone_else":
            self.talk("nobody_else", recipient=recipient, drink=drink)
        else:
            self.talk("for_requester", drink=drink)
        return "SURVEY" if self.scene.layout is not None else "ASK"

    def _drink_words(self) -> str:
        command = self.request.command
        return "your drink" if command is None or command.drink in ("custom", "none") else f"a {command.drink}"

    async def _hear(self, what: str) -> str | None:
        """Listen, with no wake word, to the answer to a question just asked aloud: once the robot has finished
        speaking, until the person stops talking. The words (typed into the UI, or transcribed), or None."""
        cfg = self.cfg.listen
        while self.talker.speaking is not None or time.monotonic() < self.mic.deaf_until:
            if (typed := self.take("layout") or self.take("command")) is not None:
                return str(typed)
            self.detail = f"Asking {what}…"
            await asyncio.sleep(0.05)
        began = time.monotonic()
        while True:
            now = time.monotonic()
            if (typed := self.take("layout") or self.take("command")) is not None:
                return str(typed)
            spoken = self.mic.speech_seconds(began)
            quiet = now - max(self.mic.last_voice, began)
            if (spoken >= 0.3 and quiet >= cfg.end_silence_s) or now - began >= cfg.max_command_s * 2:
                break
            if spoken < 0.3 and now - began >= cfg.no_speech_timeout_s * 2:
                return None
            self.detail = f"Listening to the answer: {what} ({spoken:.1f} s of speech so far). Or type it."
            await asyncio.sleep(0.1)
        self.detail = "Transcribing the answer…"
        return await asyncio.to_thread(self.asr.transcribe, self.mic.audio(began - cfg.pre_roll_s, time.monotonic()))

    async def _ask(self) -> str:
        """Find out which cup holds what: from a sentence already heard (or typed), else by asking aloud."""
        request = self.request
        request.asks += 1
        text, request.layout_text = request.layout_text, None
        if text is None:
            if request.asks > 3:
                self.say("asked three times which cup holds what - giving up")
                return "IDLE"
            self.talk("ask_layout")
            try:
                text = await self._hear("which cup holds what")
            except RuntimeError as e:
                self.say(str(e))
                text = None
            if not text or not text.strip():
                self.say("no answer to which cup holds what")
                self.talk("not_heard")
                return "IDLE"
        self.say(f"cups: “{text}”")
        self.detail = f"Asking the language model which cup “{text}” puts where…"
        try:
            layout = await asyncio.to_thread(parse_layout, text, self.language_models["layout"])
        except RuntimeError as e:
            self.slm_status = str(e)
            self.say(str(e))
            self.talk("cannot_understand")
            return "IDLE"
        self._slm_answered_by("layout", layout.model)
        if not any(where != "missing" for _, where in layout.mentions):
            self.say("could not make out which cup holds what")
            self.talk("layout_unclear")
            return "ASK" if request.want is not None and request.asks < 3 else "IDLE"
        self.scene = Scene(layout=layout)
        said = ", ".join(f"{what} {where}" for what, where in layout.mentions)
        self.say(f"layout: {said}")
        if request.want is None:   # only the cups were described: find them now, so they show tagged, then wait
            self.talk("layout_noted")
        return "SURVEY"

    async def _survey(self) -> str:
        """Find every cup on the table (one sweep of the wrist camera), place the layout on them, make the plan."""
        await self._models_loaded()
        cfg, c, request = self.cfg.check, self.cfg.cups, self.request
        if self.scene.layout is None:
            return "ASK"
        self.detail = "Raising the wrist camera to look over the table."
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"]))
        found = await (self._cups_by_hand() if self.detector is None else self._sweep_for_cups())
        # Left to right as the layout means it: a larger pan (x pan_sign) is further right as the robot sees it.
        side = cfg.pan_sign * (1 if c.left_is == "robot" else -1)
        self.scene.pans = sorted(found, key=lambda pan: side * pan)
        self.scene.base_reaches, self.scene.base_pans = {}, {}
        count = len(self.scene.pans)
        self.say(f"{count} cup(s) on the table, left to right at "
                 + ", ".join(f"pan {pan:+.0f}°" for pan in self.scene.pans))
        if count == 0:
            return self._give_up("saw no cups on the table")
        cups = self.scene.layout.cups(count)
        if isinstance(cups, str):   # the layout is kept: press Survey to look again, or say it again
            self.say(f"the layout does not fit: {cups}")
            self.talk("layout_mismatch", why=cups)
            return "ASK" if request.want is not None and request.asks < 3 else "IDLE"
        self.scene.cups = cups
        if request.want is None:   # only the cups were described: they are tagged now, ready for the next order
            self.say("cups, left to right: " + ", ".join(f"{k + 1} {what}" for k, what in enumerate(cups)))
            return "IDLE"
        plan = plan_recipe(request.want, cups, list(self.cfg.pour.order))
        if isinstance(plan, str):
            self.say(f"cannot make it: {plan}")
            self.talk("cannot_make", why=plan)
            return "IDLE"
        if request.done:   # looked over the table again partway through: what was poured stays poured
            plan.pours = [pour for pour in plan.pours if pour[0] not in request.done]
        request.plan, request.step = plan, 0
        steps = ", then ".join(f"{level} {what} from the cup {where_words(k, count)}" for what, level, k in plan.pours)
        self.say(f"plan: {steps}; made in the cup {where_words(plan.target, count)}"
                 + (" (the one nobody named)" if plan.target_guessed else "")
                 + (f"; no {' or '.join(plan.skipped)} on the table" if plan.skipped else ""))
        missing = f" There's no {' or '.join(plan.skipped)}, so I'll leave it out." if plan.skipped else ""
        self.talk("making", drink=self._drink_words(), ingredients=" and ".join(i for i, _, _ in plan.pours),
                  target=where_words(plan.target, count), missing=missing)
        return "CHECK"

    async def _sweep_for_cups(self) -> list[float]:
        """Sweep the whole pan range once and return where each cup stands: the pan that centres it. Detections
        near the picture's centre count most: there the bearing is right; the wide lens bends it towards the
        edges."""
        cfg, c = self.cfg.check, self.cfg.cups
        low, high = (self.arm.clamp({"shoulder_pan": p})["shoulder_pan"] for p in (cfg.pan_min_deg, cfg.pan_max_deg))
        start = self.arm.pos["shoulder_pan"]
        first, last = (low, high) if abs(start - low) <= abs(start - high) else (high, low)
        self.detail = f"Turning to {first:+.0f}° to start looking for the cups."
        await self.arm.goto({"shoulder_pan": first})
        # Stop and look, cups.survey_step_deg at a time (30°): a demo has only 3 minutes (CLAUDE.md), and the cup
        # detector takes about a second a picture on the Pi's CPU (0.8-1.1 s measured, 2026-12-11), too slow for a
        # moving sweep. Every cup in a picture counts, not only those near its centre (up to cups.survey_view_deg
        # out): a map of the cups found so far (cupmap) tags each one as it is seen, with its pan, and keeps the tag
        # while the arm turns on, so cups that are never all in one picture are still all found. A cup needs
        # cups.survey_min_sightings pictures, so one missed box or one stray box does not change the count.
        # (Counting only near the picture's centre, Survey saw 3 of 4 cups, 2026-12-11.)
        step = c.survey_step_deg
        side = cfg.pan_sign * (1 if c.left_is == "robot" else -1)
        cups, looks = CupMap(c.survey_match_deg, c.same_cup_deg), 0
        stops = np.linspace(first, last, max(1, int(np.ceil(abs(last - first) / step))) + 1)
        for stop in stops:
            await self.arm.goto({"shoulder_pan": float(stop)})   # the arm's own speed: it stops to look anyway
            await asyncio.sleep(0.15)   # a picture from after the arm stopped
            cups.add(self._survey_sightings(await self._detect()))
            looks += 1
            mapped = sorted(cups.found(), key=lambda cup: side * cup.pan)   # tagged as found: "2 unknown -36°"
            self.scene.pans, self.scene.cups = [cup.pan for cup in mapped], []
            self.detail = (f"Looking for every cup, stopping every {step:.0f}°: pan "
                           f"{self.arm.pos['shoulder_pan']:+.0f}° of {first:+.0f}..{last:+.0f}°, look {looks} of "
                           f"{len(stops)}; {len(mapped)} cup(s) so far"
                           + "".join(f"{', ' if k else ': '}{cup.pan:+.0f}°" for k, cup in enumerate(mapped)) + ".")
        self.arm.hold()
        kept = cups.found(c.survey_min_sightings)
        once = sorted((cup for cup in cups.found() if cup not in kept), key=lambda cup: -cup.evidence)
        layout = self.scene.layout
        if once and layout is not None and isinstance(layout.cups(len(kept)), str):
            # Fewer cups seen twice than were described: the detector missed one in a picture. Count the cups seen
            # once too, the most certain first, until the layout fits (no extra looks: a demo has 3 minutes).
            for extra in [once[:n] for n in range(1, len(once) + 1)]:
                if not isinstance(layout.cups(len(kept) + len(extra)), str):
                    self.say("counting too, seen in only one picture: a cup at pan "
                             + ", ".join(f"{cup.pan:+.0f}°" for cup in extra))
                    kept = sorted(kept + extra, key=lambda cup: cup.pan)
                    once = once[len(extra):]
                    break
        if once:
            self.say("not counted, seen in only one picture: a cup at pan "
                     + ", ".join(f"{cup.pan:+.0f}°" for cup in once))
        return [cup.pan for cup in kept]

    def _survey_sightings(self, found: list) -> list[tuple[float, float]]:
        """Survey's sightings in the last _detect: (the pan that would centre the cup, its bearing from the picture's
        centre) for every box up to cups.survey_view_deg out and not cut off by the picture's side (a cut-off cup's
        box is not centred on the cup)."""
        c, width = self.cfg.cups, self.view.get("width")
        if not found or not width:
            return []
        pan, out = self.view["detected_pan"], []
        for d in found:
            if d.box[0] <= 0.01 * width or d.box[2] >= 0.99 * width:
                continue
            bearing = self.wrist_lens.bearing(d.centre[0], width)
            if abs(bearing) <= c.survey_view_deg:
                out.append((pan + self.cfg.check.pan_sign * bearing, bearing))
        return out

    async def _cups_by_hand(self) -> list[float]:
        """No cup detector: the operator turns the arm to each cup and presses Cup here, then Cups done."""
        pans: list[float] = []
        while True:
            if (given := self.take("cups")) is not None:   # a list of pans at once
                return [float(p) for p in given]
            if self.take("cup_here"):
                pans.append(self.arm.pos["shoulder_pan"])
                self.say(f"cup {len(pans)} at pan {pans[-1]:+.0f}°")
            if self.take("cups_done"):
                return pans
            self.detail = (f"Cup detector missing: turn the arm to each cup and press Cup here ({len(pans)} so far), "
                           "then Cups done.")
            await asyncio.sleep(0.1)

    def _cube_box(self, bgr: np.ndarray):
        """The detector's best yogurt box in this picture (x1, y1, x2, y2 pixels), or None: what a grasp policy that
        takes the detector inputs is fed. Runs in the policy's thread."""
        found = self.detector.detect(bgr, self.cfg.check.confidence)
        return central(found, bgr.shape[1])[0].box if found else None

    async def _detect(self, min_score: float | None = None) -> list[vision.Detection]:
        """Yogurt cups in the next wrist frame not looked at yet, best first, scoring at least min_score
        (default check.confidence). Waiting for a new frame (up to 0.2 s)
        instead of taking whatever is newest means every camera frame is looked at once, as fast as the camera
        delivers them (30 a second) when the detector keeps up, as on the AI HAT+ 2; and consecutive detections
        are separate pictures, not the same one looked at again."""
        if self.detector is None or self.wrist.read() is None:
            await asyncio.sleep(0.05)
            return []
        waited = time.monotonic()
        while self.wrist.stamp == self._detected_stamp and time.monotonic() - waited < 0.2:
            await asyncio.sleep(0.002)
        stamp, frame = self.wrist.stamp, self.wrist.read()
        if frame is None:
            return []
        self._detected_stamp = stamp
        found = await asyncio.to_thread(self.detector.detect, frame,
                                        self.cfg.check.confidence if min_score is None else min_score)
        self.view["detections"] = [(d.box, d.score, d.label) for d in found]
        self.view["detected_pan"] = self.arm.pan_at(stamp)   # where the camera faced: says which cup each box is
        self.view["height"], self.view["width"] = frame.shape[:2]
        return found

    def _give_up(self, why: str) -> str:
        """Check failed. Normally back to Idle; in a recording session pause instead, keeping the dataset open."""
        if self.session.open:
            self.say(f"{why} - recording paused: put the cup within reach, then press Resume")
            return "SAFE_STOP"
        self.say(why)
        if self.autopilot.enabled:
            self.autopilot.pause(f"stuck: {why}")
            self.say(f"autopilot paused - {self.autopilot.paused}")
        return "IDLE"

    async def _lift_clear(self, clear_m: float = 0.12) -> None:
        """If the jaws are down near the table, lift them straight up first. Going from there straight to a pose
        nearer the base (survey, home) sweeps the open jaws back across the table and drags the cube along."""
        reach, height, pitch = kinematics.plane(self.arm.pos)
        if height >= clear_m:
            return
        for tilt in ((0,) if self.arm.pitch_lock is not None else (0, -10, 10, -20, 20)):   # never tip a held cup
            pose = kinematics.solve(self.arm.pos, reach, clear_m, pitch + tilt)
            if pose is not None and all(self.arm.limits[j][0] <= v <= self.arm.limits[j][1] for j, v in pose.items()):
                self.detail = "Lifting the jaws clear of the table first."
                try:   # stretched out, the arm sags a few degrees short of a lift: up is up enough
                    await self.arm.goto(pose, close_enough_deg=self.cfg.grasp.lift_short_ok_deg)
                except ArmError as e:   # stretched out, the shoulder sags a few degrees short: up is up enough
                    if "did not reach its target" not in str(e):
                        raise
                    self.say(f"lifting clear fell a little short ({e}) - going on")
                return

    async def _models_loaded(self) -> None:
        """Wait while the UI's picker is still loading a grasp model or yogurt detector (Check or Grasp started
        meanwhile would run without one)."""
        while self.switching_policy or self.switching_detector:
            self.detail = "Waiting for the grasp model or yogurt detector chosen in the UI to finish loading."
            await asyncio.sleep(0.1)

    async def _check(self) -> str:
        await self._models_loaded()
        if self.request.plan is not None:
            return await self._find_cup()
        cfg, request = self.cfg.check, self.request
        if request.autopilot and not self.autopilot.enabled:   # a retry after the autopilot paused or was stopped
            self.say(f"autopilot stopped ({self.autopilot.paused or 'by the operator'}) - going home")
            return "IDLE"
        pan_min, pan_max = ((self.autopilot.pan_min, self.autopilot.pan_max) if self.autopilot.enabled
                            else (cfg.pan_min_deg, cfg.pan_max_deg))
        if self.session.open:
            self.session.set_phase("positioning")
        self.detail = "Raising the wrist camera to look over the table."
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"]))
        if self.detector is None:
            self.detail = ("Yogurt detector missing: jog the arm until the cup is centred in the wrist view, "
                           "then press Yogurt centred.")
            while not self.take("found"):
                await asyncio.sleep(0.1)
        else:
            # Look where the cup was last time first (a retry). Then sweep, looking from where the survey pose
            # left the arm: first to the nearer end of the range, then all the way to the other end.
            found = False
            if request.yogurt_pan is not None:
                self.detail = "Looking where the cup was a moment ago."
                await self.arm.goto({"shoulder_pan": request.yogurt_pan})
                found = any([await self._detect(), await self._detect(), await self._detect()])
            if not found:
                start = self.arm.pos["shoulder_pan"]
                low, high = (self.arm.clamp({"shoulder_pan": p})["shoulder_pan"] for p in (pan_min, pan_max))
                legs = (low, high) if abs(start - low) <= abs(start - high) else (high, low)
                hits, looks, began, by_hand = 0, 0, time.monotonic(), False
                for leg, end in enumerate(legs, 1):
                    self.arm.set_target({"shoulder_pan": end}, cfg.sweep_speed_dps)
                    while hits < cfg.confirm_frames and not (by_hand := self.take("found")):
                        if abs(self.arm.cmd["shoulder_pan"] - end) < 0.5:
                            break   # this end reached: turn round (or, after the second end, give up)
                        hits = hits + 1 if await self._detect() else 0
                        looks += 1
                        rate = looks / max(time.monotonic() - began, 1e-3)
                        self.detail = (f"Sweeping for a yogurt cup ({'first' if leg == 1 else 'second'} pass, towards "
                                       f"{end:+.0f}°): pan {self.arm.pos['shoulder_pan']:+.0f}° of {pan_min:+.0f}.."
                                       f"{pan_max:+.0f}°, {rate:.0f} looks/s.")
                    if hits >= cfg.confirm_frames or by_hand:
                        break
                else:
                    rate = looks / max(time.monotonic() - began, 1e-3)
                    return self._give_up(f"swept the whole table and saw no yogurt ({looks} looks, {rate:.0f}/s)")
                self.arm.hold()
                if by_hand:
                    self.say("operator says the cup is centred")
                    found = None
            if found is not None and not await self._centre():
                if request.centre_failures < 3:
                    return "CHECK"
                return self._give_up("could not centre on the cup three times")
        request.yogurt_pan = self.arm.pos["shoulder_pan"]
        self.say(f"yogurt centred at pan {request.yogurt_pan:+.0f}° - arm is in the pre-grasp pose")
        return "GRASP"

    async def _find_cup(self) -> str:
        """Check while making a drink: turn to where Survey saw the cup the plan needs now, and centre on it."""
        request, c = self.request, self.cfg.cups
        k = request.cup()
        what = "the target cup" if k == request.plan.target else f"the {request.plan.pours[request.step][0]}"
        pan = self.scene.pans[k]
        self.arm.lock_roll(self.cfg.poses.survey.wrist_roll)   # no roll from here until the cup is let go
        self.detail = f"Turning to {what} ({where_words(k, len(self.scene.pans))}, pan {pan:+.0f}°)."
        await self.arm.goto(self.pose("survey", pan=pan))
        if self.detector is None:
            self.detail = f"Cup detector missing: jog the arm until {what} is centred, then press Cup centred."
            while not self.take("found"):
                await asyncio.sleep(0.1)
        else:
            for _ in range(c.find_looks):
                # a cup where Survey put this one (not just any cup: a neighbour may be nearer the picture's centre)
                if any(abs(self._pan_of(d) - pan) <= c.survey_match_deg for d in await self._detect()):
                    break
            else:
                if request.resurveys < 1:
                    request.resurveys += 1
                    self.say(f"{what} is not where it was (pan {pan:+.0f}°) - looking over the table again")
                    request.plan = None   # Survey makes the plan again; what was poured stays poured
                    return "SURVEY"
                return self._give_up(f"{what} is not where it was (pan {pan:+.0f}°)")
            if not await self._centre(near_pan=pan):
                if request.centre_failures < 3:
                    return "CHECK"
                return self._give_up(f"could not centre on {what} three times")
        self.scene.pans[k] = request.yogurt_pan = self.arm.pos["shoulder_pan"]
        self.say(f"{what} centred at pan {request.yogurt_pan:+.0f}° - grasping it")
        return "GRASP"

    def _pan_of(self, d) -> float:
        """The shoulder_pan that points at a detected cup, from where the camera faced when its picture was taken."""
        width = self.view["width"]
        return self.view["detected_pan"] + self.cfg.check.pan_sign * self.wrist_lens.bearing(d.centre[0], width)

    async def _centre(self, near_pan: float | None = None) -> bool:
        """Turn until the cup sits on the wrist camera's centre line. One look, one correction, repeat.
        near_pan: the cup to centre is the one at this pan (where Survey put it), followed as the arm turns to it
        (its own pan, looked at again each time), not whichever is nearest the centre line: a neighbour can be."""
        cfg = self.cfg.check
        deadline, misses = time.monotonic() + cfg.center_timeout_s, 0
        pictures = []   # (u, pan) of the cup in each picture: once centred, where the lens put it against the truth
        while time.monotonic() < deadline:
            await asyncio.sleep(0.2)  # let the picture settle after the last move
            found = await self._detect()
            if not found:
                misses += 1
                if misses >= 5:
                    break
                continue
            misses = 0
            width = self.view["width"]
            # The cup nearest the centre line: Check turned towards it, and its neighbours are in view too.
            if near_pan is None:
                x = central(found, width)[0].centre[0]
            else:
                near_pan, cup = min(((self._pan_of(d), d) for d in found), key=lambda e: abs(e[0] - near_pan))
                x = cup.centre[0]
            offset = (x - width / 2) / width  # fraction of the width, + = right
            self.view["offset"] = offset
            pictures.append(((x - width / 2) / (width / 2), self.view["detected_pan"]))
            if abs(offset) <= cfg.center_tolerance:
                self._lens_samples(pictures, self.view["detected_pan"])
                return True
            if self.wrist_lens.measured:   # the measured lens says how far the cup is: one turn, about
                turn = cfg.pan_sign * self.wrist_lens.bearing(x, width)
            else:                          # the pinhole guess overshoots on a wide lens: turn part of the way
                turn = cfg.pan_sign * offset * self.cfg.cameras.wrist.hfov_deg * 0.6
            self.detail = (f"Cup is {abs(offset) * 100:.0f}% of the picture to the {'right' if offset > 0 else 'left'} "
                           f"of centre: turning {turn:+.1f}°.")
            await self.arm.goto({"shoulder_pan": self.arm.pos["shoulder_pan"] + turn})
        self.request.centre_failures += 1
        self.say("lost the cup while centring on it")
        return False

    def _lens_samples(self, pictures: list[tuple[float, float]], centred_pan: float) -> None:
        """Pictures of one cup on the way to centring it: in each, the cup stood centred_pan - pan from the axis.
        Kept for Calibrate lens (only from a level camera, as in Survey: rolled or tipped, columns mean else)."""
        if not self.camera_like_survey():
            return
        sign = self.cfg.check.pan_sign
        rows = [{"u": round(u, 4), "bearing": round(sign * (centred_pan - pan), 2)}
                for u, pan in pictures if abs(u) > 0.05]
        if rows:
            with open(LENS_SAMPLES, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)

    async def _look_at_cup(self, k: int) -> None:
        """Idle, a cup's name clicked: raise the wrist camera, turn to where Survey put the cup and centre it (the
        detector's box on the centre line). Its pan is corrected to where it was centred. Idle again: back to rest."""
        tags = self.cup_tags()
        if not 0 <= k < len(tags):
            self.say(f"no cup {k + 1}: Survey has found {len(tags)}")
            return
        name, old = f"cup {k + 1} ({tags[k]['what']})", self.scene.pans[k]
        self.detail = f"Turning to {name} at pan {old:+.0f}°."
        await self.arm.goto(self.pose("survey", pan=old))
        if self.detector is None:
            self.say(f"turned to {name} where Survey put it (no cup detector to centre it)")
            return
        if await self._centre(near_pan=old):
            pan = self.view["detected_pan"]
            self.scene.pans[k] = pan
            self.say(f"{name} centred at pan {pan:+.1f}° (Survey had {old:+.1f}°); press Idle to go back to rest")

    async def _calibrate_lens(self) -> None:
        """Measure the wrist camera's lens: centre a cup, then turn 5° at a time until it leaves the picture on one
        side and then the other, and fit the lens to where the cup appeared (vision.Lens), with every picture kept
        from earlier centrings. About 30 s; once per camera, never in a demo. Needs a cup in front of the camera."""
        cfg, sign = self.cfg.check, self.cfg.check.pan_sign
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"]))
        if self.detector is None or not await self._centre():
            self.say("calibrating the lens needs a cup in front of the wrist camera: none was centred")
            return
        centre, lens, pictures = self.view["detected_pan"], self.wrist_lens, []
        for side in (1, -1):
            last_u, last_truth = 0.0, 0.0
            for step in range(1, 14):
                await self.arm.goto({"shoulder_pan": centre + side * 5 * step})
                await asyncio.sleep(0.15)
                found, width = await self._detect(), self.view["width"]
                pan = self.view["detected_pan"]
                truth = sign * (centre - pan)                  # the cup's true bearing in this picture
                expect = last_u + lens.u_for(truth) - lens.u_for(last_truth)   # where it should have moved to
                near = [(abs(u - expect), u) for d in found
                        if d.box[0] > 0.01 * width and d.box[2] < 0.99 * width
                        for u in [(d.centre[0] - width / 2) / (width / 2)]]
                best = min(near, default=None)
                self.detail = (f"Measuring the lens: {len(pictures)} pictures, the cup {abs(truth):.0f}° to the "
                               f"{'right' if truth > 0 else 'left'} of the axis.")
                if best is None or best[0] > 0.12:   # it left the picture (or is cut off by its side)
                    break
                last_u, last_truth = best[1], truth
                pictures.append((last_u, pan))
        await self.arm.goto({"shoulder_pan": centre})
        self._lens_samples(pictures, centre)
        samples = []
        with open(LENS_SAMPLES, "a+") as f:
            f.seek(0)
            for line in f:
                row = json.loads(line)
                samples.append((row["u"], row["bearing"]))
        fitted = vision.Lens.fit(samples, self.cfg.cameras.wrist.hfov_deg)
        if isinstance(fitted, str):
            self.say(f"lens not measured: {fitted}")
            return
        fitted.save(LENS_FILE)
        self.wrist_lens = fitted
        self.say(f"wrist lens {fitted.info}")

    def _watch_gripper(self, gripper: float) -> None:
        """Remember the arm pose at the moment the gripper closes: that is where the cup stood."""
        closed = gripper < self.cfg.grasp.closed_below
        if closed and not self._gripper_closed:
            self.request.grasp_pose = dict(self.arm.pos)
        self._gripper_closed = closed

    async def _grasp(self) -> str:
        """Grasp; under the autopilot also record the attempt (autopilot.AttemptRecorder) and ease the grip after."""
        ap, cfg = self.autopilot, self.cfg.grasp
        if not ap.enabled or self.session.open or (cfg.mode not in SCRIPTED and self.policy is None):
            return await self._grasp_inner()
        name = cfg.mode if cfg.mode in SCRIPTED else policy_name(self.cfg.models.act_grasp)
        self.recorder = rec = AttemptRecorder(config.path("data/autopilot"), name, cfg.fps)
        self.request.autopilot = True   # this cycle ends in Place even if the autopilot pauses meanwhile
        self._held_rule_fired = False
        if (first := self.wrist.read()) is not None:
            rec.survey(first)
        sampler = asyncio.ensure_future(self._record_steps(rec)) if cfg.mode in SCRIPTED else None
        try:
            following = await self._grasp_inner()
        except BaseException as e:
            rec.finish(success=None, interrupted=f"{type(e).__name__}: {e}")
            self.recorder = None
            raise
        finally:
            if sampler is not None:
                sampler.cancel()
            rec.close()
        # Do not keep squeezing at full force while carrying the cube: the gripper servo overheats.
        self.arm.set_target({"gripper": max(self.arm.pos["gripper"] - 4.0, 0.0)})
        if following != "VERIFY":
            self._attempt_done(False, ended_in=following)
        return following

    async def _record_steps(self, rec: AttemptRecorder) -> None:
        """The scripted cup grasp has no control steps of its own: sample it at grasp.fps."""
        period = 1.0 / self.cfg.grasp.fps
        while True:
            if not self._act_driving and (frame := self.wrist.read()) is not None:
                rec.add(frame, dict(self.arm.pos), dict(self.arm.target))
            await asyncio.sleep(period)

    def _autopilot_ready(self) -> bool:
        """Whether the autopilot may start its next attempt now; pauses it (or waits) when it must not."""
        ap = self.autopilot
        if ap.done >= ap.attempts:
            ap.pause(f"finished {ap.done} attempts ({ap.successes} succeeded)")
            self.say(f"autopilot paused - {ap.paused}")
            return False
        if free_mb(config.path("data")) < ap.min_free_mb:
            ap.pause(f"disk nearly full ({free_mb(config.path('data')):.0f} MB free)")
            self.say(f"autopilot paused - {ap.paused}")
            return False
        temps = {j: h.get("temp_c", 0) for j, h in self.arm.health.items()}
        hottest = max(temps, key=temps.get, default=None)
        if hottest is not None and temps[hottest] >= ap.max_temp_c:
            if not self._cooling:
                self.say(f"autopilot: {hottest} is at {temps[hottest]}°C - resting until every servo is below {ap.cool_c}°C")
            self._cooling = True
        if self._cooling and hottest is not None and temps[hottest] > ap.cool_c:
            self.detail = f"Autopilot resting: {hottest} at {temps[hottest]}°C, goes on below {ap.cool_c}°C."
            return False
        self._cooling = False
        return True

    def _attempt_done(self, success: bool, **info) -> None:
        """The autopilot's attempt is over: save it with its outcome and count it."""
        ap, rec = self.autopilot, self.recorder
        self.recorder = None
        ap.done += 1
        ap.successes += bool(success)
        ap.fails_in_row = 0 if success else ap.fails_in_row + 1
        if success:
            self._recoveries = 0
        entry = {"time": time.strftime("%H:%M:%S"), "policy": rec.meta["policy"] if rec else "?",
                 "success": bool(success), "held_rule": self._held_rule_fired, **info}
        if rec is not None:
            rec.finish(success=bool(success), held_rule=self._held_rule_fired, **info)
            entry["seconds"] = rec.meta.get("seconds")
            entry["dir"] = rec.dir.name
        ap.history = (ap.history + [entry])[-200:]
        self.say(f"autopilot attempt {ap.done}/{ap.attempts} ({entry['policy']}): "
                 f"{'success' if success else 'failed'} - {ap.successes} succeeded so far")
        if ap.enabled and ap.done >= ap.attempts:
            ap.pause(f"finished {ap.done} attempts ({ap.successes} succeeded)")
            self.say(f"autopilot paused - {ap.paused}")
        elif ap.enabled and ap.fails_in_row >= ap.max_fails_in_row:
            ap.pause(f"{ap.fails_in_row} failed grasps in a row")
            self.say(f"autopilot paused - {ap.paused}")

    async def _grasp_inner(self) -> str:
        await self._models_loaded()
        cfg = self.cfg.grasp
        self._gripper_closed = False
        self.request.attempts += 1
        if self.session.open:
            try:
                return await self._demonstrate()
            finally:
                self.session.discard()  # never keep half an episode when the state is interrupted
        if cfg.mode == "scripted-cup":
            return await self._cup_grasp()
        if self.policy is None:
            self.detail = ("No trained grasp policy (models/act_grasp). Record demonstrations and train one; "
                           "until then grasp by hand and press Grasp done.")
            while not self.take("grasped"):
                await asyncio.sleep(0.1)
            return "VERIFY"
        survey = self.wrist.read()   # the frame Check ended on: a two-camera policy keeps it as its survey picture
        if survey is None:
            raise RuntimeError("no wrist camera picture at the start of the grasp")
        return await self._act_grasp(survey, cfg.duration_s)

    async def _act_grasp(self, survey: np.ndarray, duration_s: float) -> str:
        """Run the ACT policy for up to duration_s, or until the gripper holds the cube (HeldRule) or the operator
        presses Grasp done: "VERIFY"."""
        self.policy.reset(survey, self.arm.pos["shoulder_pan"])
        if self.policy.relative_pan:
            self.say(f"ACT policy sees the pan relative to the start: {self.arm.pos['shoulder_pan']:.0f}° here is its "
                     f"{self.policy.pan_reference:.0f}°")
        held = HeldRule()   # the demonstrations end here, so the policy was never taught what comes after
        period, started = 1.0 / self.cfg.grasp.fps, time.monotonic()
        outcome = "VERIFY"
        self._act_driving = True
        try:
            while (elapsed := time.monotonic() - started) < duration_s:
                if self.take("grasped"):
                    break
                tick = time.monotonic()
                frame = self.wrist.read()
                if frame is None:
                    raise RuntimeError("wrist camera stopped during the grasp")
                joints = dict(self.arm.pos)
                action = await asyncio.to_thread(self.policy.act, frame, joints)
                self.arm.set_target(action, self.cfg.arm.max_speed_dps)
                if self.recorder is not None:
                    self.recorder.add(frame, joints, self.arm.target)
                self._watch_gripper(action["gripper"])
                if held.add(self.arm.pos["gripper"], action["gripper"]):
                    self._held_rule_fired = True
                    self.say(f"the gripper has the cube (stopped at {self.arm.pos['gripper']:.0f}% while still "
                             f"closing): grasp done after {elapsed:.1f} s")
                    outcome = "VERIFY"
                    break
                self.detail = (f"ACT policy is grasping (attempt {self.request.attempts}, "
                               f"{elapsed:.0f}/{duration_s} s, chunk {self.policy.replans} runs "
                               f"{self.policy.steps} steps before looking again): gripper {action['gripper']:.0f}%.")
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
        finally:
            self._act_driving = False
        self.arm.hold()
        return outcome

    async def _step_to(self, pose: dict[str, float], speed: float) -> None:
        """A small steering move: like Arm.goto, but ending a little short (the arm sagging under its own weight)
        is fine, the next look corrects it. Gives up waiting after the time the move should take, plus a second."""
        travel = max(abs(self.arm.clamp(pose)[j] - self.arm.pos[j]) for j in pose)
        self.arm.set_target(pose, speed)
        deadline = time.monotonic() + travel / speed + 1.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            if not (self.arm.connected and self.arm.torque):
                raise ArmError(self.arm.fault or "arm servos were released during a move")
            if all(abs(self.arm.pos[j] - self.arm.target[j]) < self.cfg.arm.tolerance_deg for j in pose):
                return

    async def _cup_grasp(self) -> str:
        """Grasp with grasp.mode: scripted-cup (grasp.cup). From the pose Check left the arm in (the cup centred on the
        wrist camera's line): go to the "grasp" pose (Teach / test) with the base turned grasp.cup.pan_offset_deg from
        there (shoulder_lift back to grasp.cup.shoulder_back_deg, elbow_flex and wrist_flex together, then
        shoulder_lift to the pose's value), then move the jaw tips straight in at
        that pose's height and gripper angle until the bottom-right of the picture is white, then close and lift.
        Hands back to Check if the cup was not reached."""
        c = self.cfg.grasp.cup
        start = self.pose("grasp", pan=self.arm.pos["shoulder_pan"] + c.pan_offset_deg)
        start.pop("wrist_roll")   # whatever it is now (survey's, kept by Check)
        # The shoulder first, back (with the turn and the jaws opening), then the elbow and wrist together, then the
        # shoulder forward to its grasp value: folding the elbow and wrist in high, near the body, keeps the jaw tips
        # from sweeping out across the table into a cup nearer than the target (from the survey pose the tips stay
        # within the grasp pose's reach all the way, and come down on it last).
        back = self.arm.clamp({"shoulder_lift": min(c.shoulder_back_deg, start["shoulder_lift"])})["shoulder_lift"]
        self.detail = "Scripted cup grasp: shoulder back, then elbow and wrist, then the shoulder to the grasp pose."
        fast = c.pose_speed_dps   # no cup in the jaws: no need to go gently
        await self.arm.goto({"shoulder_pan": start["shoulder_pan"], "gripper": start["gripper"],
                             "shoulder_lift": back}, fast)
        await self.arm.goto({j: start[j] for j in ("elbow_flex", "wrist_flex")}, fast)
        await self.arm.goto({"shoulder_lift": start["shoulder_lift"]}, fast)
        self.say(f"at the grasp pose, the base {c.pan_offset_deg:+.0f}° from where the cup was centred")
        outcome = await self._cup_advance(c, start)
        if outcome == "back":
            return await self._cup_retreat("the cup was not reached going straight in")
        return await self._close_and_lift(c.final_push_m)

    async def _cup_advance(self, c, start: dict[str, float]) -> str:
        """Move the jaw tips straight in from `start`: reach grows at c.speed_mps while height and gripper angle stay
        what they are there, so shoulder_lift, elbow_flex and wrist_flex all move together (kinematics.solve); the
        base stays where it is. Stretched out, the arm sags under its own weight (lower, tipped further down than
        sent), so the height and angle sent are corrected by what the servos report (grasp.cup.sag_gain). Ends when
        the picture is white ("close"), the arm is blocked ("close"), or the
        cup was not reached (max_travel_m, timeout_s, a joint limit: "back"). The operator's Grasp done ends it too."""
        w, arm = c.white, self.arm
        reach0, height, pitch = kinematics.plane(start)
        reach, joints = reach0, {**arm.pos, **start}
        body = list(kinematics.ARM)
        white_frames, last_stamp, blocked_since = 0, None, None
        fix_h = fix_p = 0.0   # what the height and the angle sent are raised by, to cancel the sag
        began = last = time.monotonic()
        period = 1 / 30   # short steps: the joints move one after another within a step, so the path stays straight
        while True:
            if self.take("grasped"):
                self.say("operator says the gripper is around the cup")
                return "close"
            await asyncio.sleep(period)
            if not (arm.connected and arm.torque):
                raise ArmError(arm.fault or "arm servos were released during a move")
            now = time.monotonic()
            dt, last = min(now - last, 0.25), now
            stamp = self.wrist.stamp
            if stamp != last_stamp and (frame := self.wrist.read()) is not None:
                last_stamp = stamp
                corner = white_fraction(frame, w.region.x, w.region.y, w.level, w.spread)
                whole = white_fraction(frame, 0.0, 0.0, w.level, w.spread)
                white_frames = white_frames + 1 if corner >= w.bottom_right and whole >= w.whole else 0
                self.detail = (f"Scripted cup grasp: {(reach - reach0) * 100:.0f} cm in, bottom right "
                               f"{corner * 100:.0f}% white (needs {w.bottom_right * 100:.0f}%), picture "
                               f"{whole * 100:.0f}% (needs {w.whole * 100:.0f}%).")
                if white_frames >= w.frames:
                    arm.hold()
                    self.say(f"the picture is white {(reach - reach0) * 100:.0f} cm in (bottom right "
                             f"{corner * 100:.0f}%) - the cup is between the jaws: closing")
                    return "close"
            off = max(abs(arm.pos[j] - arm.cmd[j]) for j in body)   # the servos are not where they were sent
            blocked_since = (blocked_since or now) if off > c.blocked_deg else None
            if blocked_since is not None and now - blocked_since >= c.blocked_s:
                arm.hold()
                self.say(f"the arm is blocked {(reach - reach0) * 100:.0f} cm in (a joint is {off:.0f}° short) - "
                         "something is touching the jaws: closing")
                return "close"
            if reach - reach0 >= c.max_travel_m or now - began > c.timeout_s:
                arm.hold()
                self.say(f"no white after {(reach - reach0) * 100:.0f} cm and {now - began:.0f} s - the cup is not "
                         "where it should be")
                return "back"
            _, seen_h, seen_p = kinematics.plane(arm.pos)
            fix_h = min(max(fix_h + c.sag_gain * dt * (height - seen_h), -0.05), 0.05)
            fix_p = min(max(fix_p + c.sag_gain * dt * (pitch - seen_p), -20.0), 20.0)
            aim_h, aim_p = max(height + fix_h, c.min_tip_m), pitch + fix_p
            step = c.speed_mps * dt if reach - kinematics.plane(arm.cmd)[0] < 0.02 else 0.0   # not while it lags
            pose = kinematics.solve(joints, reach + step, aim_h, aim_p)
            if pose is not None and step > 0:
                # The joints must keep up with each other, or the path bends (height and angle drift): slow the
                # advance down to what the fastest joint can do at 70% of c.speed_dps.
                rate = max(abs(pose[j] - joints[j]) for j in pose) / dt
                if rate > 0.7 * c.speed_dps:
                    step *= 0.7 * c.speed_dps / rate
                    pose = kinematics.solve(joints, reach + step, aim_h, aim_p)
            if pose is None or any(abs(arm.clamp(pose)[j] - pose[j]) > 0.01 for j in pose):
                arm.hold()
                self.say(f"the arm cannot go further than {(reach - reach0) * 100:.0f} cm in at this height")
                return "back"
            rate = max(abs(pose[j] - joints[j]) for j in pose) / max(dt, 0.02)
            reach, joints = reach + step, {**joints, **pose}
            arm.set_target(pose, min(max(1.5 * rate, 10.0), c.speed_dps))   # every joint arrives within the step

    async def _cup_retreat(self, why: str) -> str:
        """The cup grasp gave up: lift the jaws clear of the table, then look for the cup again (Check), at most
        three times."""
        self.arm.hold()
        await self._lift_clear()
        if self.request.attempts < 3:
            self.say(f"{why} - looking for the cup again")
            return "CHECK"
        return self._give_up(why)

    async def _close_and_lift(self, push_m: float) -> str:
        """The end of the cup grasp: push the open jaws push_m further along the gripper, close them, lift the cup
        grasp.lift_m."""
        g = self.cfg.grasp
        reach, height, pitch = kinematics.plane(self.arm.pos)
        down = np.radians(pitch)
        pushed = kinematics.solve(self.arm.pos, reach + push_m * np.cos(down),
                                  max(g.cup.min_tip_m, height - push_m * np.sin(down)), pitch)
        if pushed is not None and push_m > 0:
            self.detail = f"Pushing the open jaws {push_m * 100:.1f} cm further, around the cup."
            await self._step_to(pushed, g.lift_speed_dps / 2)
        self.detail = "Closing the gripper on the cup."
        await self.arm.goto({"gripper": g.squeeze_pct})
        self._watch_gripper(g.squeeze_pct)
        await asyncio.sleep(g.squeeze_s)
        reach, height, pitch = kinematics.plane(self.arm.pos)
        if (lifted := kinematics.solve(self.arm.pos, reach, height + g.lift_m, pitch)) is not None:
            self.detail = f"Lifting the cup {g.lift_m * 100:.0f} cm."
            try:
                await self.arm.goto(lifted, g.lift_speed_dps)
            except ArmError as e:
                # Stretched out, the shoulder and elbow sag 3-4° short of a lift (as in every "did not reach its
                # target" in the logs: shoulder_lift +3.0..4.1°, elbow_flex +2.2..2.8°), just past the arm's 3°
                # tolerance: up is up enough for Verify to look. Much further off is something else: stop.
                off = max(abs(self.arm.pos[j] - lifted[j]) for j in lifted if j != "gripper")
                if "did not reach its target" not in str(e) or off > g.lift_short_ok_deg:
                    raise
                self.say(f"lifting the cup fell a little short ({e}) - going on")
        self.arm.hold()
        return "VERIFY"

    async def _demonstrate(self) -> str:
        """A take of a recording session (_take), with wrist_roll locked for its whole length if the session says so
        (grasp demonstrations: the robot's own grasp never turns the roll either)."""
        if not self.session.settings.get("lock_roll"):
            return await self._take()
        self.arm.lock_roll(self.arm.cmd["wrist_roll"])
        try:
            return await self._take()
        finally:
            self.arm.lock_roll(None)

    async def _level_start(self) -> None:
        """A pour take starts as the robot's own pour does, where Carry leaves the cup: level, at pour.height_m.
        The cup is kept at the pitch it is held at now; the operator brought it over the target cup in the reset."""
        p = self.cfg.pour
        reach, height, _ = kinematics.plane(self.arm.pos)
        self.arm.lock_pitch(self.arm.pitch())
        try:
            pose = self._level_pose(reach, p.height_m, p.height_m - 0.05)
            if pose is None:
                self.say(f"cannot hold the cup level at {p.height_m * 100:.0f} cm here - the take starts where it is")
                return
            self.detail = f"Putting the cup level at {p.height_m * 100:.0f} cm, where the robot's own pours start."
            await self.arm.goto(pose, self.cfg.arm.carry_speed_dps)
        finally:
            self.arm.lock_pitch(None)

    async def _policy_drives(self, number: int, pour: bool) -> str | None:
        """A correction take (HG-DAgger, Kelly et al. 2019): the trained policy drives from where the take starts, as
        it does on its own, while the operator watches with the leader arm in hand.

        Take over (or the policy using up the episode time) stops it where it is: None, and the take then records the
        operator's correction from there (sync, record, End Episode), so the dataset gains exactly the states this
        policy gets itself into. When the policy thinks it is done (the gripper holds the cup / the cup is tipped
        pour.tilt_deg) the arm holds and the operator says which: Policy did it ("fine": nothing recorded, the
        episode counts as done) or Take over."""
        session, s = self.session, self.session.settings
        policy = self.pour_policy if pour else self.policy
        if policy is None:
            raise RuntimeError("no trained policy is loaded to correct: " + (
                "set pour.mode: act and models.act_pour" if pour else "choose a grasp model on the robot page"))
        for stale in ("take_over", "policy_fine"):
            self.take(stale)
        frame = self.wrist.read()
        if frame is None:
            raise RuntimeError("no wrist camera picture at the start of the take")
        policy.reset(frame, self.arm.pos["shoulder_pan"])
        roll0, held = self.arm.cmd["wrist_roll"], HeldRule()
        period, limit = 1.0 / self.cfg.grasp.fps, s["episode_time_s"]
        session.policy_runs += 1
        session.set_phase("policy")
        self.say(f"episode {number}: the policy drives - press Take over the moment it goes wrong")
        finished = False
        self._act_driving = True
        try:
            while True:
                tick = time.monotonic()
                elapsed = tick - session.phase_started
                if self.take("take_over"):
                    why = "you took over"
                    break
                if self.take("policy_fine"):
                    session.fine += 1
                    return "fine"
                if finished:
                    self.detail = (f"Episode {number}: the policy thinks it is done. Policy did it, or Take over "
                                   "and finish it yourself.")
                    await asyncio.sleep(0.1)
                    continue
                if elapsed >= limit:
                    why = f"the policy did not finish in {limit} s"
                    break
                frame = self.wrist.read()
                if frame is None:
                    raise RuntimeError("wrist camera stopped while the policy drove")
                action = await asyncio.to_thread(policy.act, frame, dict(self.arm.pos))
                if pour:
                    action.pop("gripper", None)   # never let go of the cup mid-pour
                self.arm.set_target(action, self.cfg.arm.max_speed_dps)
                if pour:
                    finished = abs(self.arm.pos["wrist_roll"] - roll0) >= self.cfg.pour.tilt_deg
                else:
                    self._watch_gripper(action["gripper"])
                    finished = held.add(self.arm.pos["gripper"], action["gripper"])
                if finished:
                    self.arm.hold()
                    session.set_phase("policy_done")
                    self.say(f"episode {number}: the policy thinks it is done after {elapsed:.1f} s - "
                             "Policy did it, or Take over")
                    continue
                self.detail = (f"POLICY DRIVING episode {number} ({elapsed:.0f} of {limit} s): Take over the moment "
                               "it goes wrong.")
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
        finally:
            self._act_driving = False
            self.arm.hold()
        session.takeovers += 1
        self.say(f"episode {number}: {why} after {time.monotonic() - session.phase_started:.1f} s - match the "
                 "leader arm to the follower, then finish the job; only your part is recorded")
        return None

    async def _take(self) -> str:
        """Record one demonstration, as LeLab records: the leader arm drives and the motion is recorded.

        1. Wait until the leader is held where the follower already is, so the follower never jumps.
        2. Record until End Episode (saved), Re-record (discarded) or the episode time running out
           (discarded and recorded again, as in LeLab: only takes you end yourself are kept).
        3. Reset: the leader still drives, nothing is recorded, until Start Next Episode or the reset
           time runs out. Then the next episode begins where the reset left the arm (or, from the survey
           pose, with Check finding the cup again); after the last one the session ends and the arm
           holds where it is.
        """
        session, s = self.session, self.session.settings
        period, fast = 1.0 / self.cfg.grasp.fps, self.cfg.arm.max_speed_dps
        number = session.saved + 1
        pour = s.get("kind") == "pour"
        doing = ("move the cup over the target cup and tip it until it pours, then End Episode" if pour
                 else "grasp the cup, lift it a little, hold still, then End Episode")

        if s.get("level_start"):
            await self._level_start()
        # The take records the pan relative to here, where it starts (a grasp: the cup centred by Check or wherever
        # the reset left the arm; a pour: over the target cup), also the operator's correction of a policy, which
        # started here too. Older datasets go on recording the absolute pan (lab.RELATIVE_PAN).
        session.pan_zero = self.arm.pos["shoulder_pan"] if s.get("relative_pan") else None
        outcome, frames, noise, corrected = None, 0, None, False
        if s.get("correct"):   # HG-DAgger: the policy drives first; only the operator's takeover is recorded
            outcome = await self._policy_drives(number, pour)
            corrected = outcome is None
        if outcome is None:
            session.set_phase("syncing")
            locked = self.arm.roll_lock   # the leader's roll does not count: the follower's stays where it is
            while True:  # 1
                leader = await asyncio.to_thread(session.leader_pose)
                gap = {j: leader[j] - self.arm.pos[j] for j in BODY if not (locked is not None and j == "wrist_roll")}
                worst = max(gap, key=lambda j: abs(gap[j]))
                if abs(gap[worst]) < 12:
                    break
                self.detail = (f"Episode {number}: {'take over - ' if corrected else ''}bring the leader arm to the "
                               f"follower's pose - {worst} is {gap[worst]:+.0f}° off. Recording starts by itself when "
                               "they match.")
                await asyncio.sleep(0.1)

            for stale in ("end_recording", "rerecord"):  # presses meant for an earlier phase
                self.take(stale)
            # DART: a perturbed take sends the follower leader + smooth noise, but saves the clean leader pose
            # as the action, so the dataset holds "drifted state -> what the human meant" pairs (see dart.py).
            # A correction is never perturbed: the policy's own drift is the perturbation there.
            noise = (dart.Perturbation(self.cfg.dart) if not corrected and random.random() < s["dart_fraction"]
                     else None)
            session.set_phase("recording")
            note = " (perturbed)" if noise else " (your correction)" if corrected else ""
            self.say(f"recording episode {number}{note}: {doing}")
            frames, last = 0, time.monotonic()
            while outcome is None:  # 2
                tick = time.monotonic()
                elapsed = tick - session.phase_started
                action = self.arm.clamp(await asyncio.to_thread(session.leader_pose))  # the label: human intent
                if locked is not None:   # what the follower really does with its roll locked: the label must say so too
                    action["wrist_roll"] = locked
                frame = self.wrist.read()
                sent = self.arm.clamp(noise.apply(action, tick - last)) if noise else action
                last = tick
                self.arm.set_target(sent, fast)
                self._watch_gripper(action["gripper"])
                if frame is not None:
                    await asyncio.to_thread(session.add, dict(self.arm.pos), action, frame)
                    frames += 1
                if self.take("end_recording"):
                    outcome = "save"
                elif self.take("rerecord"):
                    outcome = "rerecord"
                elif elapsed >= s["episode_time_s"]:
                    outcome = "timeout"
                else:
                    drift = " (PERTURBED: the follower drifts, steer it back)" if noise else ""
                    self.detail = (f"RECORDING episode {number} of {s['num_episodes']}{drift}: {elapsed:.0f} of "
                                   f"{s['episode_time_s']} s, {frames} frames: {doing}.")
                    await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))

        seconds = time.monotonic() - session.phase_started
        if outcome == "fine":
            self.say(f"episode {number}: the policy did it by itself - nothing recorded ({session.fine} of "
                     f"{session.policy_runs} policy runs so far needed no correction)")
        elif outcome == "save" and frames > 0:
            session.set_phase("saving")
            self.detail = f"Saving episode {number}…"
            total = await asyncio.to_thread(session.save, noise is not None, corrected)
            kind = ", perturbed" if noise else ", a correction" if corrected else ""
            self.say(f"episode {number} saved ({frames} frames, {seconds:.1f} s{kind}); "
                     f"{s['dataset']} has {total} episodes")
        else:
            session.discard()
            why = {"save": "no wrist frames arrived", "rerecord": "operator pressed Re-record",
                   "timeout": f"the {s['episode_time_s']} s episode time ran out"}[outcome]
            self.say(f"episode {number} discarded ({why}) - it will be recorded again")

        done = session.saved + session.fine >= s["num_episodes"]
        self.take("end_reset")
        session.set_phase("resetting")
        limit = s["reset_time_s"]
        while True:  # 3
            elapsed = time.monotonic() - session.phase_started
            if self.take("end_reset") or (limit and elapsed >= limit):
                break
            self.arm.set_target(self.arm.clamp(await asyncio.to_thread(session.leader_pose)), fast)
            left = f"{limit - elapsed:.0f} s left" if limit else "no time limit"
            if done:
                self.detail = (f"All {s['num_episodes']} episodes recorded. Put the cup down with the leader arm "
                               f"and open the gripper; then Finish ({left}).")
            elif s["from_survey"]:
                self.detail = (f"Reset, not recording ({left}): put the cup somewhere new with the leader arm and "
                               "open the gripper. Then the arm moves to the survey pose by itself and looks for it.")
            else:
                self.detail = (f"Reset, not recording ({left}): put the cup somewhere new and open the gripper, then "
                               "hold the leader arm where the next take should start: it starts from there.")
            await asyncio.sleep(period)

        if done:
            self.arm.hold()
            await asyncio.to_thread(session.close, "all episodes recorded")
            self.say(f"recording session finished: {session.last['saved']} episode(s) saved to {s['dataset']}")
            return "SAFE_STOP"
        self.request = Request()  # a fresh search for the next episode
        return self.episode_start()

    async def _verify(self) -> str:
        if self.request.plan is not None:
            return await self._verify_cup()
        cfg = self.cfg.verify
        self.detail = "Lifting the cup in front of the wrist camera to check the grasp."
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"], gripper=False))
        scripted = cfg.mode == "scripted"
        if not scripted and self.verifier is None:
            self.detail = ("Grasp-verification model not trained yet: is the yogurt in the gripper? "
                           "Press Held or Not held.")
            while (held := self.take("held")) is None:
                await asyncio.sleep(0.1)
            p = 1.0 if held else 0.0
        else:
            # scripted: no model at all. A cup in the jaws fills the gripper box with white (the model was trained on
            # a cube and scores cups 0.1-0.5), and the jaws stopped part-shut. model: P(held) from grasp_verify.
            scores, whites, started = [], [], time.monotonic()
            while time.monotonic() - started < cfg.window_s:
                if (frame := self.wrist.read()) is not None:
                    if scripted:
                        x1, y1, x2, y2 = vision.gripper_box_pixels(frame.shape[1], frame.shape[0], self.cfg.gripper_box)
                        whites.append(white_fraction(frame[y1:y2, x1:x2], 0.0, 0.0, cfg.white_level, cfg.white_spread))
                        self.view["held_p"] = sum(whites) / len(whites)
                    else:
                        scores.append(await asyncio.to_thread(self.verifier.prob, frame))
                        self.view["held_p"] = sum(scores) / len(scores)
                await asyncio.sleep(0.05)
            seen = whites if scripted else scores
            p = sum(seen) / len(seen) if seen else 0.0
            need = cfg.white_box if scripted else cfg.threshold
            held = p >= need and (not scripted or self.arm.pos["gripper"] <= self.cfg.cups.held_pct[1])
        what, need = ("gripper box white", cfg.white_box) if scripted else ("P(held)", cfg.threshold)
        gripper = self.arm.pos["gripper"]
        if self.autopilot.enabled or self.request.autopilot:
            # Two judges; verify.autopilot_judge picks which one decides, and each attempt records both.
            # gripper: lifted to the Verify pose, the gripper itself tells: stopped part-closed (5-17 %) = something is
            # between the jaws; closed (~1 %) = nothing. model: P(held) from grasp_verify on the gripper box.
            gripper_says, model_says = 5.0 <= gripper <= 17.0, held
            judge = "model" if cfg.get("autopilot_judge", "gripper") == "model" and (
                scripted or self.verifier is not None) else "gripper"
            held = model_says if judge == "model" else gripper_says
            if gripper_says != model_says:
                self.say(f"verify judges disagree: {what} = {p:.2f} says {'held' if model_says else 'empty'}, "
                         f"gripper at {gripper:.0f}% says {'held' if gripper_says else 'empty'} - {judge} decides")
            if self.recorder is not None:
                self._attempt_done(bool(held), p_held=round(float(p), 3), gripper=round(gripper, 1), judge=judge,
                                   model_says=bool(model_says), gripper_says=bool(gripper_says))
        elif self.recorder is not None:
            self._attempt_done(bool(held), p_held=round(float(p), 3), gripper=round(gripper, 1))
        if held:
            self.say(f"yogurt is in the gripper ({what} = {p:.2f})")
            return "PLACE" if self.autopilot.enabled or self.request.autopilot else "HANDOFF"

        self.say(f"grasp failed ({what} = {p:.2f}, need {need:.2f}) - looking for the cup again")
        return "CHECK"

    async def _verify_cup(self) -> str:
        """Verify while making a drink. The cup stood upright on the table, so from here on its pitch and roll are
        kept as they are now. No lift to the survey pose (that would tip it): the gripper says whether it holds the
        cup, having stopped part-shut (cups.held_pct); the operator's Held / Not held decides instead if pressed."""
        request, c = self.request, self.cfg.cups
        if self.arm.roll_lock is None:
            self.arm.lock_roll(self.arm.cmd["wrist_roll"])
        self.arm.lock_pitch(self.arm.pitch())
        request.pitch0, request.roll0 = self.arm.pitch_lock, self.arm.roll_lock
        if request.grasp_pose is None:   # grasped by hand (Grasp done): the cup stood where the gripper is now
            request.grasp_pose = dict(self.arm.pos)
        reach, height, _ = kinematics.plane(self.arm.pos)
        grasped_at = kinematics.plane(request.grasp_pose)[1] if request.grasp_pose else height
        if height < grasped_at + self.cfg.grasp.lift_m / 2:
            lifted = self._level_pose(reach, grasped_at + self.cfg.grasp.lift_m, height)
            if lifted is not None:
                self.detail = "Lifting the cup a little, level."
                await self.arm.goto(lifted, self.cfg.arm.carry_speed_dps)
        started, held = time.monotonic(), None
        while held is None and time.monotonic() - started < self.cfg.verify.window_s:
            held = self.take("held")
            self.detail = f"Is the cup in the gripper? It stopped at {self.arm.pos['gripper']:.0f}% open."
            await asyncio.sleep(0.05)
        gripper = self.arm.pos["gripper"]
        if held is None:
            held = c.held_pct[0] <= gripper <= c.held_pct[1]
            how = f"gripper stopped at {gripper:.0f}% (held: {c.held_pct[0]}..{c.held_pct[1]}%)"
        else:
            how = "the operator says so"
        if held:
            self.say(f"the cup is in the gripper ({how}); keeping it level at {request.pitch0:.0f}° down")
            return "CARRY" if request.step < len(request.plan.pours) else "HANDOFF"
        self.say(f"grasp failed ({how}) - letting go and looking again")
        request.grasp_pose = None
        await self.arm.goto({"gripper": self.cfg.grasp.release_pct})
        self.arm.lock_pitch(None)
        await self._back_off()
        return "CHECK"

    def _level_pose(self, reach: float, height: float, lowest: float) -> dict[str, float] | None:
        """The pose that holds the cup level (the locked pitch) at reach, as high as `height` allows: if wrist_flex
        cannot keep the pitch there, a centimetre lower at a time, down to `lowest`. None if nowhere fits."""
        pitch, (low, high) = self.arm.pitch_lock, self.arm.limits["wrist_flex"]
        for h in np.arange(height, min(lowest, height) - 1e-9, -0.01):
            pose = kinematics.solve(self.arm.pos, reach, float(h), pitch)
            if pose is not None and low <= pose["wrist_flex"] <= high and all(
                    self.arm.limits[j][0] <= pose[j] <= self.arm.limits[j][1] for j in ("shoulder_lift", "elbow_flex")):
                return pose
        return None

    async def _move_cup(self, pan: float, reach: float, height: float, doing: str, final: dict | None = None,
                        turned=None, slack: float = 0.0, lifted=None) -> None:
        """Carry the held cup, level, to (pan, reach, height): up to the carrying height where it is, round, across,
        then down (to `final`'s shoulder_lift and elbow_flex if given: a pose known to fit, such as where the cup was
        grasped). Up first so it never sweeps through the other cups. turned: awaited once round, with the arm
        still; it returns (pan, reach) to go on to instead (Carry measures the target cup there). slack: if the cup
        cannot be held level at `height` this far out, it goes as high as it can, at most this far below it.
        lifted: awaited once up at the carrying height, before turning (Carry checks the cup is in the jaws)."""
        speed = self.cfg.arm.carry_speed_dps
        here_reach, here_height, _ = kinematics.plane(self.arm.pos)
        high = max(self.cfg.pour.carry_height_m, height)
        for step in ("up", "round", "across", "down"):
            # Worked out at each step, not before: turned() (in "round") changes the reach the last two go to.
            place = {"up": (here_reach, max(here_height, high), here_height), "round": None,
                     "across": (reach, high, height - slack), "down": (reach, height, height - slack)}[step]
            self.detail = f"{doing}: {step}."
            if place is None:
                await self.arm.goto({"shoulder_pan": pan}, speed)
                if turned is not None:
                    pan, reach = await turned()
                    if abs(pan - self.arm.pos["shoulder_pan"]) > 0.5:   # the lip's offset, for the measured distance
                        await self.arm.goto({"shoulder_pan": pan}, speed)
                continue
            if step == "down" and final is not None:
                await self.arm.goto({j: final[j] for j in ("shoulder_lift", "elbow_flex")}, speed)
                continue
            pose = self._level_pose(*place)
            if pose is None:
                r, h, _ = place
                raise ArmError(f"cannot carry the cup level to {r * 100:.0f} cm out, {h * 100:.0f} cm up "
                               f"at {self.arm.pitch_lock:.0f}° down")
            if step == "down" and (got := kinematics.plane(pose)[1]) < height - 0.005:
                self.say(f"{reach * 100:.0f} cm out the cup can only be held level {got * 100:.1f} cm up, "
                         f"not {height * 100:.1f}")
            await self.arm.goto(pose, speed)
            if step == "up" and lifted is not None:
                await lifted()

    async def _back_off(self) -> None:
        """Let go of the cup: draw the open jaws back along the gripper, clear of it, then lift."""
        reach, height, pitch = kinematics.plane(self.arm.pos)
        back = self.cfg.pour.retreat_m
        pose = None
        if self.arm.pitch_lock is not None:
            pose = self._level_pose(reach - back * np.cos(np.radians(pitch)), height + back * np.sin(np.radians(pitch)),
                                    height)
        if pose is not None:
            self.detail = "Drawing the jaws back from the cup."
            await self.arm.goto(pose)
        else:
            self.say("cannot draw the jaws straight back from the cup here - lifting them off it instead")
        self.arm.lock_pitch(None)
        self.arm.lock_roll(None)
        await self._lift_clear()

    async def _carry(self) -> str:
        """Carry the ingredient cup, level, over the target cup: its pouring lip over the target cup's centre.

        Where the target cup is comes from the base camera alone (basedist.py): the arm turns to where Survey put it,
        so the base camera, which turns with the arm, looks straight at it; its width there says how far out it
        stands and its place in the picture its pan. Measured once per drink. Not calibrated, or not seen: Safe
        Stop, holding the cup (it is never poured where the target cup is only guessed to be)."""
        request, p = self.request, self.cfg.pour
        what, level, _ = request.plan.pours[request.step]
        if what in request.done:
            self.say(f"the {what} has already been poured - putting it back")
            return "PUT_BACK"
        target = request.plan.target
        survey_pan = self.scene.pans[target]
        aim = {"pan": self.scene.base_pans.get(target, survey_pan)}   # the base camera's, once it has measured
        if not self.cfg.cups.base_distance.calibrated:
            raise RuntimeError("the base camera's distance is not calibrated: calibrate it in the Lab's Calibration "
                               "tab, then try again")

        def over(reach: float) -> tuple[float, float]:
            """The pan and jaw reach that put the held cup's centre over the centre of the target cup, `reach` out
            at aim["pan"]. The side grasp holds the cup held_side_m to the side of the arm's line, so the arm
            points asin(held_side / reach) short of the target cup and the jaws stop sqrt(reach² - held_side²)
            out; then pan_offset_deg and lip_ahead_m move it on for the tipped cup's lip. The pour policy learnt
            its moves from right over the target cup, where its takes start (pan 0 in them): none of this."""
            if self.pour_policy is not None:
                return aim["pan"], reach
            side = min(p.held_side_m, 0.9 * reach)
            ahead = float(np.sqrt(reach ** 2 - side ** 2))
            pan = aim["pan"] - float(np.degrees(np.arctan2(side, ahead))) + p.pan_offset_deg
            return pan, ahead - p.lip_ahead_m

        async def measure() -> tuple[float, float]:
            reach = self.scene.base_reaches.get(target)
            if reach is None:
                seen = await self.measure_from_base(survey_pan)
                if seen is None:
                    raise RuntimeError(f"the base camera did not see the target cup at pan {survey_pan:+.0f}° - "
                                       "holding the cup (Return puts it back)")
                reach = self.scene.base_reaches[target] = seen["reach"]
                aim["pan"] = self.scene.base_pans[target] = seen["cup_pan"]
                self.say(f"base camera: the target cup is {reach_words(reach)} at pan {aim['pan']:+.1f}° "
                         f"(Survey: {survey_pan:+.1f}°)")
            return over(reach)

        self.talk("adding", level="" if level == "normal" else ("a little" if level == "little" else "lots of"),
                  ingredient=what)
        known = self.scene.base_reaches.get(target)
        # Still to be measured: turn straight to the target cup first, so the base camera looks right at it, as it was
        # calibrated; measure() then gives the pan and reach to go on to.
        pan, reach = over(known) if known else (aim["pan"], kinematics.plane(self.arm.pos)[0])
        try:
            await self._move_cup(pan, reach, p.height_m, f"Carrying the {what} over the target cup", turned=measure,
                                 slack=p.height_slack_m, lifted=self._cup_still_held)
        except CupNotHeld as e:
            self.say(f"the {what} is not in the gripper ({e}) - opening it and looking for the cup again")
            request.grasp_pose = None
            await self.arm.goto({"gripper": self.cfg.grasp.release_pct})
            self.arm.lock_pitch(None)
            self.arm.lock_roll(None)
            return "CHECK"
        request.carried = request.step
        return "POUR"

    async def _cup_still_held(self) -> None:
        """Up at carry height, before anything is carried anywhere: is the cup in the jaws? Verify cannot tell (an
        empty gripper also stops at the squeeze_pct it was sent to). The held cup sits in the same place in the wrist
        picture in every pose and fills verify.carry_check.region with white; empty jaws show the room instead.
        Raises CupNotHeld. A few new pictures, no detector: about 0.2 s. No wrist picture: it cannot tell, goes on."""
        v = self.cfg.verify
        c = v.carry_check
        whites, seen, began = [], self.wrist.stamp, time.monotonic()
        while len(whites) < c.frames and time.monotonic() - began < 1.0:
            if self.wrist.stamp != seen and (frame := self.wrist.read()) is not None:
                seen = self.wrist.stamp
                h, w = frame.shape[:2]
                part = frame[int(h * c.region.y1):int(h * c.region.y2), int(w * c.region.x1):int(w * c.region.x2)]
                whites.append(white_fraction(part, 0.0, 0.0, v.white_level, v.white_spread))
            await asyncio.sleep(0.01)
        if not whites:
            self.say("no wrist picture to check the cup is held - carrying on")
            return
        white = float(np.median(whites))
        self.view["held_p"] = white
        if white < c.white:
            raise CupNotHeld(f"{white:.0%} of the cup's place in the picture is white, need {c.white:.0%}")

    async def measure_from_base(self, pan: float, looks: int | None = None) -> dict | None:
        """How far out the cup standing at `pan` is, from the base camera, with the arm still: up to `looks`
        pictures (cups.base_distance.looks), stopping at the first that shows it. None if none did. Each picture
        is one detection, ~1 s on the Pi's CPU."""
        bd, hfov = self.cfg.cups.base_distance, self.cfg.cameras.base.hfov_deg
        if self.detector is None:
            return None
        still = time.monotonic()
        for _ in range(looks or bd.looks):
            # a frame taken after the arm stopped (the camera turns with it)
            while self.base.stamp - self.cfg.base_camera.latency_s < still and time.monotonic() - still < 1.0:
                await asyncio.sleep(0.01)
            frame = self.base.read()
            if frame is None:
                return None
            height, width = frame.shape[:2]
            # Its own, lower score bar: a cup this near is big and cut off by the picture's bottom edge, which the
            # detector scores low; only the cup straight ahead is taken, so a weak sighting is no risk.
            found = await asyncio.to_thread(self.detector.detect, frame, min(bd.confidence, self.cfg.check.confidence))
            d = basedist.pick(found, width, height, self.bearing_for(pan), bd, hfov)
            if d is None and bd.near_labels:
                # A cup this near, cut off by the picture's bottom, is something else to the COCO detector (a
                # "chair" in 2026-12-12's 25 cm picture) but its box is still the cup's: take such a box, when it
                # is the one straight ahead and whole, but only with a firm score.
                near = await asyncio.to_thread(self.detector.detect, frame, bd.near_confidence, list(bd.near_labels))
                d = basedist.pick(near, width, height, self.bearing_for(pan), bd, hfov)
                found = found + near
            self.base_seen = {"t": time.monotonic(), "size": (width, height), "pan": pan,
                              "box": None if d is None else d.box,
                              "boxes": [x.box for x in found], "scores": [round(x.score, 2) for x in found]}
            if d is not None:
                frac = (d.box[2] - d.box[0]) / width
                reach = basedist.reach(frac, bd)
                self.base_seen.update(width=frac, reach=reach)
                if bd.calibrated:   # where it stands, in pan: only the calibration knows the camera's real lens
                    cam = self.cfg.base_camera
                    bearing = vision.bearing_deg((d.box[0] + d.box[2]) / 2, width, hfov)
                    self.base_seen["cup_pan"] = (self.arm.pos["shoulder_pan"] + cam.yaw_deg
                                                 + cam.pan_sign * basedist.angle(bearing, reach, bd, hfov))
                return dict(self.base_seen)
            await asyncio.to_thread(cv2.imwrite, str(config.ROOT / "runs" / "base_distance_miss.jpg"), frame)
            still = time.monotonic()
        return None

    async def _pour(self) -> str:
        """Tip the cup over the target (wrist_roll, the one move that may tip it), pour as much as the amount needs,
        tip it back upright. Scripted with pour.flow: see the flow start, then a steady stream (_pour_by_flow).
        Otherwise: tip by tilt_deg and hold for pour.seconds. Safe Stop here tips it back first (_safe_stop)."""
        request, p = self.request, self.cfg.pour
        what, level, _ = request.plan.pours[request.step]
        if what in request.done:
            return "PUT_BACK"
        roll0 = request.roll0
        tipped = roll0 + p.roll_sign * p.tilt_deg
        low, high = self.arm.limits["wrist_roll"]
        if not low <= tipped <= high:
            raise ArmError(f"cannot tip the cup to wrist_roll {tipped:.0f}° (its range is {low:.0f}..{high:.0f}°): "
                           "check pour.tilt_deg and pour.roll_sign")
        seconds = p.seconds[what][level]
        self.arm.lock_roll(None)
        try:
            # From the first degree of tipping it counts as poured, also if it is interrupted: a resumed recipe may
            # pour too little, never twice.
            request.done.append(what)
            said = None
            if self.pour_policy is None and p.flow.enabled:
                if self.wrist.read() is None:
                    self.say("no wrist camera picture to watch the flow in - pouring by time instead")
                else:
                    said = await self._pour_by_flow(what, level, roll0, seconds)
            if said is None:
                if self.pour_policy is not None:
                    await self._pour_policy(what, roll0)
                else:
                    self.detail = f"Tipping the {what} into the target cup."
                    await self.arm.goto({"wrist_roll": tipped}, p.tilt_speed_dps)
                started = time.monotonic()
                while (left := seconds - (time.monotonic() - started)) > 0 and not self.take("poured"):
                    self.view["countdown"] = left
                    self.detail = f"Pouring {level} {what}: {left:.1f} of {seconds} s left."
                    await asyncio.sleep(0.05)
                said = f"poured {level} {what} ({seconds} s)"
            self.detail = f"Tipping the {what} back upright."
            await self.arm.goto({"wrist_roll": roll0}, p.tilt_speed_dps)
        finally:
            self.arm.lock_roll(roll0)
            if self.arm.pitch_lock is None:   # the pour policy moved freely: level the cup again, as it was
                self.arm.lock_pitch(request.pitch0)
        self.say(said)
        return "PUT_BACK"

    async def _wrist_frame(self, seen: float) -> tuple[float, np.ndarray | None]:
        """The next wrist frame newer than `seen` (its stamp), waiting up to 0.2 s for it."""
        waited = time.monotonic()
        while self.wrist.stamp == seen and time.monotonic() - waited < 0.2:
            await asyncio.sleep(0.003)
        return self.wrist.stamp, self.wrist.read()

    async def _pour_by_flow(self, what: str, level: str, roll0: float, seconds: float) -> str:
        """Pour a steady stream (pourflow.py): tip fast to just short of where a full cup would pour, creep on
        until the flow box sees the liquid at the lip (or the operator presses Flowing), then tip as the volume
        left needs for rate_ml_s, for `seconds`. Returns what to say about it."""
        f = self.cfg.pour.flow
        cup = pourflow.Cup(f.cup_radius_m, f.cup_height_m)
        sign = self.cfg.pour.roll_sign

        def tilt() -> float:
            return sign * (self.arm.pos["wrist_roll"] - roll0)

        def roll(angle: float) -> dict:
            return {"wrist_roll": roll0 + sign * min(angle, self.cfg.pour.tilt_deg)}

        watch, trace = pourflow.FlowWatch(f), pourflow.Trace(what, level, f.save_crops)
        self.view["flow"] = {"score": 0.0, "threshold": f.threshold}
        fast = max(0.0, cup.tilt_for(f.full_ml) - f.margin_deg)
        self.detail = f"Tipping the {what} to {fast:.0f}°, just before a full cup would pour."
        await self.arm.goto(roll(fast), self.cfg.pour.tilt_speed_dps, close_enough_deg=3)
        # The reference from here, tipped: what the fast tip turned in the picture (light, shadows) is not flow.
        seen, frame = await self._wrist_frame(self.wrist.stamp)   # a new picture, from after the tip
        if frame is None:
            raise RuntimeError("no wrist picture to watch the pour with")
        watch.reference(frame)

        # Creep on, watching the lip.
        self.arm.set_target(roll(f.max_onset_deg), f.creep_dps)
        onset, why = None, "seen"
        deadline = time.monotonic() + (f.max_onset_deg - tilt()) / f.creep_dps + 3
        while onset is None:
            if time.monotonic() > deadline:
                self.arm.hold()
                raise ArmError(f"the wrist did not tip the cup past {tilt():.0f}° (heading for {f.max_onset_deg}°)")
            seen, frame = await self._wrist_frame(seen)
            if frame is None:
                raise RuntimeError("wrist camera stopped during the pour")
            score = watch.score(frame)
            self.view["flow"]["score"] = score
            trace.add(tilt(), score, "creep", frame if f.save_crops else None, f.box)
            if self.take("flowing"):
                trace.mark("operator_flowing", round(tilt(), 1))
                onset, why = tilt(), "pressed"
            elif watch.flowing:
                onset = tilt() - f.creep_dps * f.latency_s
            elif tilt() >= f.max_onset_deg - 1:
                onset, why = tilt(), "never seen"
            else:
                self.detail = (f"Tipping the {what} slowly, watching for the flow: {tilt():.0f}°, the lip "
                               f"{score:.2f} changed (flowing at {f.threshold:.2f}).")
        onset = max(onset, 0.0)
        volume = cup.volume_ml(onset)
        want = f.rate_ml_s * seconds
        trace.mark("onset_deg", round(onset, 1))
        trace.mark("onset_by", why)
        trace.mark("volume_ml", round(volume, 1))
        if why == "never seen":
            self.say(f"no flow seen up to {onset:.0f}°: taking it as the start (check pour.flow.box and threshold)")

        # Pour: follow the volume down.
        self.arm.hold()
        started, poured = time.monotonic(), 0.0
        while (elapsed := time.monotonic() - started) < seconds and not self.take("poured"):
            poured = min(want, f.rate_ml_s * elapsed)
            goal = cup.tilt_for(max(volume - poured, 0.0)) + f.lead_deg
            self.arm.set_target(roll(goal), self.cfg.arm.max_speed_dps)
            self.view["countdown"] = seconds - elapsed
            self.detail = (f"Pouring {level} {what}: {poured:.0f} of {want:.0f} ml, tipped {tilt():.0f}° "
                           f"(the flow started at {onset:.0f}°, about {volume:.0f} ml in the cup).")
            seen, frame = await self._wrist_frame(seen)
            if frame is not None:
                self.view["flow"]["score"] = watch.score(frame)
                trace.add(tilt(), watch.last, "pour", frame if f.save_crops and elapsed < 1.0 else None, f.box)
        poured = min(want, f.rate_ml_s * (time.monotonic() - started))
        trace.mark("poured_ml", round(poured, 1))
        trace.mark("end_deg", round(tilt(), 1))
        await asyncio.to_thread(trace.save)
        self.arm.hold()
        short = f" - the cup held only about {volume:.0f} ml" if want > volume else ""
        return (f"poured {level} {what}: flow {'seen' if why == 'seen' else why} at {onset:.0f}° (about "
                f"{volume:.0f} ml in the cup), {poured:.0f} ml over {seconds} s{short}")

    async def _pour_policy(self, what: str, roll0: float) -> None:
        """The pour policy (pour.mode act) drives every joint, as in its demonstrations, until it has tipped the cup
        pour.tilt_deg; then the arm holds and Pour times the amount. Not tipped within pour.duration_s: an error."""
        p = self.cfg.pour
        self.arm.lock_pitch(None)   # the demonstrations were free; Pour levels the cup again after
        frame = self.wrist.read()
        if frame is None:
            raise RuntimeError("no wrist camera picture at the start of the pour")
        self.pour_policy.reset(frame, self.arm.pos["shoulder_pan"])
        period, started = 1.0 / self.cfg.grasp.fps, time.monotonic()
        while (elapsed := time.monotonic() - started) < p.duration_s:
            tick = time.monotonic()
            if (frame := self.wrist.read()) is None:
                raise RuntimeError("wrist camera stopped during the pour")
            action = await asyncio.to_thread(self.pour_policy.act, frame, dict(self.arm.pos))
            action.pop("gripper", None)   # never let go of the cup mid-pour
            self.arm.set_target(action, self.cfg.arm.max_speed_dps)
            tipped = abs(self.arm.pos["wrist_roll"] - roll0)
            if tipped >= p.tilt_deg:
                self.arm.hold()
                return
            self.detail = (f"Pour policy is tipping the {what} into the target cup: {tipped:.0f}° of {p.tilt_deg}° "
                           f"({elapsed:.0f}/{p.duration_s} s).")
            await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
        self.arm.hold()
        raise RuntimeError(f"the pour policy did not tip the {what} {p.tilt_deg}° in {p.duration_s} s")

    async def _put_back_cup(self) -> str:
        """Put the held cup down, level, where it was grasped; let go; then the next pour, or the target cup."""
        request = self.request
        if request.grasp_pose is None:
            self.say("I do not know where the cup stood (the grasp was done by hand): holding it - "
                     "take the cup, then press Return")
            return "SAFE_STOP"
        reach, height, _ = kinematics.plane(request.grasp_pose)
        await self._move_cup(request.grasp_pose["shoulder_pan"], reach, height, "Putting the cup back",
                             final=request.grasp_pose)
        await self.arm.goto({"gripper": self.cfg.grasp.release_pct})
        await self._back_off()
        request.grasp_pose, request.attempts, request.centre_failures = None, 0, 0
        if request.step >= len(request.plan.pours):   # the drink itself, which nobody took
            return "RETURN"
        request.step += 1
        return "CHECK"

    async def _put_back(self) -> str:
        if self.request.plan is not None:
            return await self._put_back_cup()
        return await self._put_back_free()

    def _locate(self, person: Person) -> float:
        """Where is this person now? Their tracked face; else the nearest face to where they were; else memory."""
        faces = self.faces.visible()
        # other people's faces; there may be no requester (Handoff reached by jumping straight to a state)
        taken = {p.id for p in [self.request.requester, *self.request.others] if p is not None and p is not person}
        match = next((f for f in faces if f.id == person.id), None)
        if match is None:
            near = [f for f in faces if f.id not in taken
                    and abs(f.pan - person.pan) <= self.cfg.handoff.max_face_shift_deg]
            match = min(near, key=lambda f: abs(f.pan - person.pan), default=None)
        if match is not None:
            person.id, person.pan = match.id, match.pan
        self.view["target_seen"] = match is not None
        return person.pan

    async def _handoff(self) -> str:
        cfg, request = self.cfg.handoff, self.request
        target = request.target or Person(None, 0.0)
        request.target = target
        pan = self._locate(target)
        role = request.target_role or "person"
        self.detail = f"Turning to the {role} ({self._person_name(target)}), then reaching out."
        if self.arm.carrying:   # up clear of the other cups first, level
            reach, height, _ = kinematics.plane(self.arm.pos)
            # As high as cfg.lift_height_m, or as high as the wrist can hold the cup level at this distance and tilt
            # (a cup grasped from steeply above cannot be taken that high), in steps of 2 cm down to where it is.
            lifts = [h for h in np.arange(cfg.lift_height_m, height, -0.02)] + [height]
            for k, lift in enumerate(lifts):
                try:
                    await self._move_cup(self.arm.pos["shoulder_pan"], reach, float(lift), "Lifting the drink")
                    break
                except ArmError as e:
                    if k == len(lifts) - 1 or not str(e).startswith("cannot carry the cup level"):
                        raise
        await self.arm.goto({"shoulder_pan": pan})
        await self.arm.goto(self.pose("handoff", pan=pan, gripper=False))
        self.talk("offer_other" if request.target_role == "other" else "offer_requester", drink=self._drink_words())
        deadline, above, reminded = time.monotonic() + cfg.timeout_s, None, False
        while (left := deadline - time.monotonic()) > 0:
            if not reminded and left < cfg.timeout_s / 2:   # half the wait gone and nobody has taken it
                self.talk("remind")
                reminded = True
            pan_now = self._locate(target)
            if abs(pan_now - self.arm.target["shoulder_pan"]) > 8:  # they moved: follow, gently
                self.arm.set_target({"shoulder_pan": pan_now}, self.cfg.listen.follow_speed_dps / 2)
            taken = self.take("grabbed")
            if self.grab_model is None:
                waiting = "hand-off model not trained yet: press Taken when the person holds the cup"
            else:
                p = 0.0
                if (frame := self.wrist.read()) is not None:
                    p = await asyncio.to_thread(self.grab_model.prob, frame)
                self.view["grab_p"] = p
                above = (above or time.monotonic()) if p >= cfg.threshold else None
                taken = taken or (above is not None and time.monotonic() - above >= cfg.hold_s)
                waiting = f"P(grabbed) = {p:.2f}, lets go at {cfg.threshold:.2f}"
            self.view["countdown"] = left
            self.detail = (f"Holding the yogurt out to the {request.target_role or 'person'} "
                           f"({self._person_name(target)}); {waiting}. Giving up in {left:.0f} s.")
            if taken:
                self.say("the cup was taken - letting go")
                self.talk("taken")
                await self.arm.goto({"gripper": cfg.release_pct})
                await asyncio.sleep(cfg.release_wait_s)
                await self._hold_until_hand_away(cfg)
                self.arm.lock_pitch(None)
                self.arm.lock_roll(None)
                return "RETURN"
            await asyncio.sleep(0.05)
        self.say(f"nobody took the yogurt in {cfg.timeout_s} s - putting it back")
        # Without the grasp pose it cannot be put back (_put_back holds it in Safe Stop): ask once more instead.
        self.talk("not_taken" if request.grasp_pose is not None else "remind")
        return await self._put_back()

    async def _hold_until_hand_away(self, cfg) -> None:
        """After letting go in Handoff: keep the pose until the hand has pulled the cup away (P(grabbed) under the
        threshold for cfg.clear_s), at most cfg.clear_timeout_s, so retracting never knocks the cup out of the person's
        hand. Without a hand-off model there is nothing to check: release_wait_s was all the wait."""
        if self.grab_model is None:
            return
        began, below = time.monotonic(), None
        while (now := time.monotonic()) - began < cfg.clear_timeout_s:
            if (frame := self.wrist.read()) is not None:
                p = await asyncio.to_thread(self.grab_model.prob, frame)
                self.view["grab_p"] = p
                below = (below or now) if p < cfg.threshold else None
                self.detail = f"Cup let go: holding still until the hand pulls it away (P(grabbed) = {p:.2f})."
                if below is not None and now - below >= cfg.clear_s:
                    return
            await asyncio.sleep(0.05)
        self.say(f"the cup is still held after {cfg.clear_timeout_s:.0f} s - retracting anyway")

    async def _put_back_free(self) -> str:
        request = self.request
        if request.grasp_pose is None:
            self.say("I do not know where the cup stood (the grasp was done by hand): holding it - "
                     "take the cup, then press Return")
            return "SAFE_STOP"
        pan = request.grasp_pose["shoulder_pan"]
        self.detail = "Carrying the yogurt back to where it was picked up."
        await self.arm.goto(self.pose("survey", pan=pan, gripper=False))
        await self.arm.goto({j: request.grasp_pose[j] for j in BODY})
        await self.arm.goto({"gripper": self.cfg.grasp.release_pct})
        await self._lift_clear()
        await self.arm.goto(self.pose("survey", pan=pan))
        self.say("yogurt is back where it was")
        return "RETURN"

    async def _place(self) -> str:
        """The operator's Place button: put the cube in the gripper down somewhere on the table, then go home.
        Somewhere = the arm pose at the grasp of a random demonstration (config/place_poses.json, from
        yogurt-train's make_grasp_dataset.py takes): a spot the arm reaches at table height."""
        poses = json.loads(config.path("config/place_poses.json").read_text())
        pose = dict(random.choice(poses))
        pose["wrist_roll"] = place_roll(pose["wrist_roll"], self.autopilot.roll_jitter_deg, self.arm.limits["wrist_roll"])
        self.request.grasp_pose = pose
        self.say(f"placing the cube at pan {self.request.grasp_pose['shoulder_pan']:.0f}° "
                 f"(one of {len(poses)} demonstrated grasp poses)")
        return await self._put_back()

    async def _recover(self) -> str:
        """Autopilot only, after a move fell short: count the attempt in progress as failed, open the gripper (let
        go of whatever it pressed on), lift straight up, look over the table again and carry on from Idle."""
        if self.recorder is not None:
            self._attempt_done(False, ended_in="RECOVER")
        self.say(f"recovering from a move that fell short ({self._recoveries} of 3 allowed in a row)")
        self.detail = "Recovering: opening the gripper and lifting clear."
        await self.arm.goto({"gripper": self.cfg.grasp.release_pct})
        await self._lift_clear()
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"]))
        return "IDLE"

    async def _return(self) -> str:
        await self._lift_clear()
        self.detail = "Returning home."
        await self.arm.goto(self.pose("idle"))
        return "IDLE"

    async def _safe_stop(self) -> str:
        self.arm.hold()
        if self.arm.roll_lock is not None and abs(self.arm.cmd["wrist_roll"] - self.arm.roll_lock) > 1:
            # Stopped with the cup tipped (Pour): frozen there it would go on pouring. Turn it back upright first.
            self.arm.set_target({"wrist_roll": self.arm.roll_lock}, self.cfg.pour.tilt_speed_dps)
            self.say("tipping the cup back upright, then holding")
        if self.arm.pitch_lock is not None:   # and level (the pour policy may have tipped it with wrist_flex too)
            try:
                self.arm.lock_pitch(self.arm.pitch_lock)
            except ArmError as e:
                self.say(f"cannot bring the cup level here ({e}) - holding it as it is")
        await asyncio.Event().wait()  # until the operator picks a state

    async def _killed(self) -> str:
        await asyncio.Event().wait()  # until the operator reconnects
