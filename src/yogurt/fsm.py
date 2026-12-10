"""The state machine: Idle -> Listen -> Parse -> Check -> Grasp -> Verify -> Handoff -> Return,
plus Safe Stop (freeze, servos powered) and Killed (everything disconnected).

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
import base64
import json
import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import audio, config, dart, infer, kinematics, lab, vision
from .arm import BODY, JOINTS, Arm, ArmError
from .autopilot import AttemptRecorder, Autopilot, free_mb, place_roll
from .collect import ImageCapture
from .grasp import HeldRule, Look, Start, progress, servo_step
from .parse import Command, parse_command
from .talk import Talker, addressed

log = logging.getLogger("yogurt.fsm")


def policy_name(folder: str) -> str:
    """A grasp policy folder as the UI shows it: models/act_survey/040000/pretrained_model -> act_survey/040000."""
    name = str(folder).strip("/").removeprefix("models/")
    return name.removesuffix("/pretrained_model") or name


CLAUDE_STATUS = "not loaded: grasp.mode is claude (Claude drives from the laptop: python3 tools/claude_pilot.py)"
HYBRID = "hybrid:"   # the grasp picker's id for a policy folder used in the hybrid grasp: "hybrid:" + folder

STATES = ["IDLE", "LISTEN", "PARSE", "CHECK", "GRASP", "VERIFY", "HANDOFF", "RETURN", "PLACE", "RECOVER", "SAFE_STOP",
          "KILLED"]
SESSION_STATES = ("CHECK", "GRASP", "SAFE_STOP")  # a recording session survives only these
# States that use faces, in which the wrist camera looks for them too (Check, Grasp, Verify: it watches the cup).
WRIST_FACE_STATES = ("IDLE", "LISTEN", "PARSE", "HANDOFF")
YOGURT_LABELS = ["yogurt", "cup", "bowl"]  # "yogurt" from our fine-tuned detector, the others from COCO


@dataclass
class Person:
    id: int | None      # face-tracker id, None if only a direction is known
    pan: float          # shoulder_pan angle that points the arm at them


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


class Brain:
    def __init__(self, cfg, arm: Arm, mic: audio.Mic, wrist, base):
        self.cfg, self.arm, self.mic, self.wrist, self.base = cfg, arm, mic, wrist, base
        self.faces = vision.FaceTracker(cfg.cameras.base.hfov_deg, cfg.base_camera.forget_s, cfg.base_camera.same_face)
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
        self.view: dict = {}
        self.signals: dict = {}
        self.models: dict = {}          # name -> "ready" | "missing ..." | "error ..."
        self._task: asyncio.Future | None = None
        self._forced: str | None = None
        self._why = ""
        self._gripper_closed = False
        self.slm_status = "loading…"
        self.cube_track = vision.CubeTrack(100)   # the Lab's live cube tracking (_track_cube)
        self.tracking = 0                         # how many tracked wrist feeds are open
        self.switching_policy = False
        self.switching_detector = False   # use_detector is loading one
        self.autopilot = Autopilot()               # unattended grasp-and-place cycles (autopilot.py)
        self._recoveries = 0   # RECOVERs since the last successful attempt (the autopilot stops after 3)
        self.recorder: AttemptRecorder | None = None   # the grasp attempt being recorded, until Verify judges it
        self._held_rule_fired = False
        self._act_driving = False    # the ACT policy is sending the arm's targets (and records its own steps)
        self.pilot_observation: dict | None = None   # the Claude grasp's current step, for the laptop's pilot
        self._cooling = False
        self._detected_stamp = 0.0   # the wrist frame _detect last looked at: each frame is looked at once
        self.load_models()
        threading.Thread(target=self._warm_up_language_model, name="slm-warm-up", daemon=True).start()

    def _warm_up_language_model(self) -> None:
        """Ask the language model one question now, so the first real command does not wait for it to load."""
        try:
            parse_command("give me the yogurt", self.cfg.slm.url, self.cfg.slm.model, timeout_s=180)
            self.slm_status = f"ready ({self.cfg.slm.model})"
        except RuntimeError as e:
            self.slm_status = str(e)

    # ---- models -----------------------------------------------------------------------------

    def load_models(self) -> None:
        """(Re)load every model file that exists. A missing model just leaves its state to the operator."""
        paths = self.cfg.models

        def grasp_policy(folder):
            from .grasp import GraspPolicy
            return GraspPolicy(folder, self.cfg, detect=self._cube_box if self.detector is not None else None)

        attempt = self._load_model
        self.wake = attempt("wake_word", lambda f: audio.WakeWord(f, self.cfg.wake.threshold))
        self._load_detector()
        self.verifier = attempt("grasp_verify", lambda f: vision.Classifier(infer.load(f)))
        self.grab_model = attempt("handoff_grab", lambda f: vision.Classifier(infer.load(f)))
        for name, model in (("grasp_verify", self.verifier), ("handoff_grab", self.grab_model)):
            if model is not None and model.gripper_box != dict(self.cfg.gripper_box):
                trained_on = model.gripper_box or "the whole picture"
                self.models[name] = f"ready, but trained on {trained_on}, not gripper_box: retrain"
        if self.cfg.grasp.mode in ("act", "hybrid"):
            self.policy = None   # let the old policy go before the new one is loaded: the Pi has little memory
            self.policy = attempt("act_grasp", grasp_policy)
            if self.policy is not None:
                self.models["act_grasp"] = self._policy_status(paths.act_grasp)
        elif self.cfg.grasp.mode == "scripted":
            self.policy = None
            self.models["act_grasp"] = "not loaded: grasp.mode is scripted (no model needed)"
        elif self.cfg.grasp.mode == "claude":
            self.policy = None
            self.models["act_grasp"] = CLAUDE_STATUS
        else:
            raise ValueError(f"grasp.mode is {self.cfg.grasp.mode!r}: it must be act, scripted, hybrid or claude")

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
                                         lambda f: vision.YogurtDetector(infer.load(f), YOGURT_LABELS))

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
                labels = [label for label in YOGURT_LABELS if repr(label) in names]
            else:
                labels = list(names.values()) if isinstance(names, dict) else list(names or [])
            if not set(labels) & set(YOGURT_LABELS):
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
        hybrid = ", then the scripted grasp (hybrid)" if self.cfg.grasp.mode == "hybrid" else ""
        return f"ready: {policy_name(folder)}{hybrid}"

    def grasp_policies(self) -> dict:
        """The grasp choices for the UI: every ACT policy folder under models/ (one with LeRobot's config.json of
        type act), on its own and followed by the scripted grasp (hybrid), plus the scripted grasp; and which one is
        in use."""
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
        hybrids = [{**p, "id": HYBRID + p["id"], "name": f"{p['name']}, then the scripted grasp"} for p in found]
        mode = self.cfg.grasp.mode
        current = (mode if mode in ("scripted", "claude")
                   else ("hybrid:" if mode == "hybrid" else "")
                   + str(config.path(self.cfg.models.act_grasp).relative_to(config.ROOT)))
        return {"policies": [{"id": "scripted", "name": "Scripted grasp (no model)", "cameras": ["wrist"]},
                             {"id": "claude", "name": "Claude, from the laptop (tools/claude_pilot.py)",
                              "cameras": ["wrist", "base"]}, *found,
                             *hybrids],
                "current": current, "switching": self.switching_policy}

    def use_grasp_policy(self, choice: str) -> None:
        """Grasp with this policy folder, this policy then the scripted grasp ("hybrid:" + folder), "claude" or
        "scripted" from now on (an id from grasp_policies). Blocks while the policy loads (a few seconds): call it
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
            if choice == "scripted":
                self.cfg.grasp["mode"] = "scripted"
                self.policy = None
                self.models["act_grasp"] = "not loaded: grasp.mode is scripted (no model needed)"
            elif choice == "claude":
                self.cfg.grasp["mode"] = "claude"
                self.policy = None
                self.models["act_grasp"] = CLAUDE_STATUS
            else:
                hybrid = choice.startswith(HYBRID)
                folder = choice.removeprefix(HYBRID)
                same = (self.policy is not None and self.cfg.grasp.mode in ("act", "hybrid")
                        and config.path(folder) == config.path(self.cfg.models.act_grasp))
                self.cfg.grasp["mode"] = "hybrid" if hybrid else "act"
                self.cfg.models["act_grasp"] = folder
                if not same:   # the same policy on its own or after the approach: no reload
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
            self.say("grasp model is now " + ("the scripted grasp" if choice == "scripted" else
                                              "Claude, driven from the laptop" if choice == "claude" else
                                              f"{policy_name(choice.removeprefix(HYBRID))}, then the scripted grasp"
                                              if choice.startswith(HYBRID) else policy_name(choice)))
        finally:
            self.switching_policy = False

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

    def signal(self, name: str, value=True) -> None:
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
            self.talker.stop()
        elif not self.arm.connected:
            raise ArmError("the arm is disconnected - press Reconnect first")
        self._forced, self._why = state, why
        if self._task is not None:
            self._task.cancel()

    # ---- Lab recording sessions --------------------------------------------------------------

    async def start_session(self, raw: dict) -> None:
        """Start recording demonstrations: the leader arm does the grasp, from where the arm is or from Check."""
        settings = lab.settings(raw, self.cfg)
        if self.session.busy:
            raise RuntimeError("a recording session is already running")
        if lab.LOCK.locked():
            raise RuntimeError("a dataset is being changed: wait until that has finished")
        self._check_can_record()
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
        self.say(f"recording session: {settings['num_episodes']} episode(s) into {settings['dataset']}, "
                 f"each starting {start}")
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
        await self.arm.goto(self.pose("idle"))
        entered, hits = time.monotonic(), 0
        while True:
            now = time.monotonic()
            if self.autopilot.enabled and now - entered > 1.5 and self._autopilot_ready():
                self.say(f"autopilot: attempt {self.autopilot.done + 1} of {self.autopilot.attempts}")
                self.request.autopilot = True
                return "CHECK"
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
            command = await asyncio.to_thread(parse_command, request.heard, self.cfg.slm.url, self.cfg.slm.model)
            self.slm_status = f"ready ({self.cfg.slm.model})"
        except RuntimeError as e:
            if "language model" in str(e):
                self.slm_status = str(e)
            self.say(str(e))
            self.talk("cannot_understand")
            return "IDLE"
        request.command = command
        if not command.give_yogurt:
            if request.heard.strip():
                self.say("that was not a request for the yogurt")
                self.talk("not_a_request")
            else:
                self.say("no words were made out in the command")
                self.talk("not_heard")
            return "IDLE"
        if command.recipient == "someone_else" and request.others:
            # "him"/"her": the other person standing closest to the speaker
            request.target = min(request.others, key=lambda p: abs(p.pan - request.requester.pan))
            request.target_role = "other"
        else:
            request.target, request.target_role = request.requester, "requester"
        note = " (asked for someone else, but nobody else is in view)" \
            if command.recipient == "someone_else" and not request.others else ""
        self.say(f"yogurt goes to “{command.recipient_words or 'me'}” = the {request.target_role}, "
                 f"{self._person_name(request.target)}{note}")
        # Say back what was understood: who it is for, and when nobody else is in view, that it goes to the speaker.
        recipient = addressed(command.recipient_words) or "them"
        if request.target_role == "other":
            self.talk("for_other", recipient=recipient)
        elif command.recipient == "someone_else":
            self.talk("nobody_else", recipient=recipient)
        else:
            self.talk("for_requester")
        return "CHECK"

    def _cube_box(self, bgr: np.ndarray):
        """The detector's best yogurt box in this picture (x1, y1, x2, y2 pixels), or None: what a grasp policy that
        takes the detector inputs is fed. Runs in the policy's thread."""
        found = self.detector.detect(bgr, self.cfg.check.confidence)
        return found[0].box if found else None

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
        for tilt in (0, -10, 10, -20, 20):
            pose = kinematics.solve(self.arm.pos, reach, clear_m, pitch + tilt)
            if pose is not None and all(self.arm.limits[j][0] <= v <= self.arm.limits[j][1] for j, v in pose.items()):
                self.detail = "Lifting the jaws clear of the table first."
                try:
                    await self.arm.goto(pose)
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
        cfg, request = self.cfg.check, self.request
        if request.autopilot and not self.autopilot.enabled:   # a retry after the autopilot paused or was stopped
            self.say(f"autopilot stopped ({self.autopilot.paused or 'by the operator'}) - going home")
            return "IDLE"
        pan_min, pan_max = ((self.autopilot.pan_min, self.autopilot.pan_max) if self.autopilot.enabled
                            else (cfg.pan_min_deg, cfg.pan_max_deg))
        if self.session.open:
            self.session.set_phase("positioning")
        await self._lift_clear()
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

    async def _centre(self) -> bool:
        """Turn until the cup sits on the wrist camera's centre line. One look, one correction, repeat."""
        cfg = self.cfg.check
        deadline, misses = time.monotonic() + cfg.center_timeout_s, 0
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
            offset = (found[0].centre[0] - width / 2) / width  # fraction of the picture width, + = right
            self.view["offset"] = offset
            if abs(offset) <= cfg.center_tolerance:
                return True
            turn = cfg.pan_sign * offset * self.cfg.cameras.wrist.hfov_deg * 0.6
            self.detail = (f"Cup is {abs(offset) * 100:.0f}% of the picture to the {'right' if offset > 0 else 'left'} "
                           f"of centre: turning {turn:+.1f}°.")
            await self.arm.goto({"shoulder_pan": self.arm.pos["shoulder_pan"] + turn})
        self.request.centre_failures += 1
        self.say("lost the cup while centring on it")
        return False

    def _watch_gripper(self, gripper: float) -> None:
        """Remember the arm pose at the moment the gripper closes: that is where the cup stood."""
        closed = gripper < self.cfg.grasp.closed_below
        if closed and not self._gripper_closed:
            self.request.grasp_pose = dict(self.arm.pos)
        self._gripper_closed = closed

    async def _grasp(self) -> str:
        """Grasp; under the autopilot also record the attempt (autopilot.AttemptRecorder) and ease the grip after."""
        ap, cfg = self.autopilot, self.cfg.grasp
        if not ap.enabled or self.session.open or (cfg.mode not in ("scripted", "claude") and self.policy is None):
            return await self._grasp_inner()
        name = (cfg.mode if cfg.mode in ("scripted", "claude") else ("hybrid+" if cfg.mode == "hybrid" else "")
                + policy_name(self.cfg.models.act_grasp))
        self.recorder = rec = AttemptRecorder(config.path("data/autopilot"), name, cfg.fps)
        self.request.autopilot = True   # this cycle ends in Place even if the autopilot pauses meanwhile
        self._held_rule_fired = False
        if (first := self.wrist.read()) is not None:
            rec.survey(first)
        sampler = (asyncio.ensure_future(self._record_steps(rec)) if cfg.mode in ("scripted", "hybrid", "claude")
                   else None)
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
        """The scripted grasp has no control steps of its own: sample it at grasp.fps (in a hybrid grasp, once the
        ACT policy, which records its own steps, has handed over)."""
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
        if cfg.mode == "scripted":
            return await self._scripted_grasp()
        if cfg.mode == "claude":
            return await self._claude_grasp()
        if self.policy is None:
            self.detail = ("No trained grasp policy (models/act_grasp). Record demonstrations and train one; "
                           "until then grasp by hand and press Grasp done.")
            while not self.take("grasped"):
                await asyncio.sleep(0.1)
            return "VERIFY"
        survey = self.wrist.read()   # the frame Check ended on: a two-camera policy keeps it as its survey picture
        if survey is None:
            raise RuntimeError("no wrist camera picture at the start of the grasp")
        if cfg.mode == "hybrid":
            return await self._hybrid_grasp(survey)
        return await self._act_grasp(survey, cfg.duration_s)

    async def _act_grasp(self, survey: np.ndarray, duration_s: float, handoff: asyncio.Event | None = None) -> str:
        """Run the ACT policy for up to duration_s, or until the gripper holds the cube (HeldRule) or the operator
        presses Grasp done: "VERIFY". In a hybrid grasp (handoff given) also until handoff is set, and running out
        of time hands over too: "handoff"."""
        self.policy.reset(survey, self.arm.pos["shoulder_pan"])
        if self.policy.relative_pan:
            self.say(f"ACT policy sees the pan relative to the start: {self.arm.pos['shoulder_pan']:.0f}° here is its "
                     f"{self.policy.pan_reference:.0f}°")
        held = HeldRule()   # the demonstrations end here, so the policy was never taught what comes after
        period, started = 1.0 / self.cfg.grasp.fps, time.monotonic()
        doing = "grasping" if handoff is None else "reaching for the cube (then the scripted grasp)"
        outcome = "VERIFY" if handoff is None else "handoff"
        self._act_driving = True
        try:
            while (elapsed := time.monotonic() - started) < duration_s:
                if self.take("grasped"):
                    outcome = "VERIFY"
                    break
                if handoff is not None and handoff.is_set():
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
                self.detail = (f"ACT policy is {doing} (attempt {self.request.attempts}, "
                               f"{elapsed:.0f}/{duration_s} s, chunk {self.policy.replans} runs "
                               f"{self.policy.steps} steps before looking again): gripper {action['gripper']:.0f}%.")
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
        finally:
            self._act_driving = False
        self.arm.hold()
        return outcome

    async def _hybrid_grasp(self, survey: np.ndarray) -> str:
        """Grasp with grasp.mode: hybrid. The ACT policy reaches for the cube from the survey pose, as in its
        demonstrations, while the detector watches the cube; once it has grown grasp.hybrid.handoff_at of the way
        to its grasp size (or went behind the jaws, or the policy's grasp.hybrid.duration_s are up), the scripted
        grasp lines it up between the jaws, closes and lifts. If the policy grasps it on its own: Verify.
        survey: the frame Check ended on, which a two-camera policy takes as its survey picture."""
        h = self.cfg.grasp.hybrid
        watch = {"last": None, "grown": 0.0, "why": ""}
        handoff = asyncio.Event()
        watcher = asyncio.ensure_future(self._watch_for_handoff(h.handoff_at, watch, handoff))
        try:
            outcome = await self._act_grasp(survey, h.duration_s, handoff)
        finally:
            watcher.cancel()
        if outcome != "handoff":
            return outcome
        why = watch["why"] or (f"the ACT policy's {h.duration_s} s are up with the cube {watch['grown'] * 100:.0f}% "
                               "of the way to its grasp size")
        reach, height, pitch = kinematics.plane(self.arm.pos)
        self.say(f"{why} (gripper {reach * 100:.0f} cm out, {height * 100:.0f} cm up, {pitch:.0f}° down) - handing "
                 "over to the scripted grasp")
        return await self._scripted_grasp(last=watch["last"], phase="Scripted grasp after ACT")

    async def _watch_for_handoff(self, handoff_at: float, watch: dict, handoff: asyncio.Event) -> None:
        """While the ACT policy drives: follow the cube in the wrist picture (watch["last"], watch["grown"]) and set
        handoff once it has grown handoff_at of the way to its grasp size, or was lost behind the jaws."""
        s, start, misses = self.cfg.grasp.script, None, 0
        while True:
            look = await self._look(watch["last"])
            if look is None:
                misses += 1
                last = watch["last"]
                if misses >= 4 and last is not None and last.y + last.size / 2 >= s.jaws_y:
                    watch["why"] = (f"the cube went behind the jaws (its box reached "
                                    f"{(last.y + last.size / 2) * 100:.0f}% down the picture)")
                    handoff.set()
                    return
                await asyncio.sleep(0.03)   # no new picture yet, or nothing in it
                continue
            misses, watch["last"] = 0, look
            start = start or Start(look, *kinematics.plane(self.arm.pos)[1:])
            watch["grown"] = grown = progress(look, start, self.cfg.grasp.script.target)
            if grown >= handoff_at:
                watch["why"] = f"the cube has grown {grown * 100:.0f}% of the way to its grasp size"
                handoff.set()
                return

    async def _look(self, last: Look | None = None) -> Look | None:
        """The cube in the newest wrist frame, as fractions of the picture, or None if it is not seen. A new cube
        must score check.confidence; the one the approach already follows (last) only grasp.script.track_confidence,
        if it is within track_jump of where it was: as the jaws come in front of it, the detector's score falls
        while its box stays right."""
        s = self.cfg.grasp.script
        found = await self._detect(None if last is None else s.track_confidence)
        if not found:
            return None
        width, height = self.view["width"], self.view["height"]
        seen = [(d, Look((d.box[0] + d.box[2]) / 2 / width, (d.box[1] + d.box[3]) / 2 / height,
                         (d.box[3] - d.box[1]) / height)) for d in found]
        if last is not None:   # the nearest to where it was, if near enough
            seen = sorted((p for p in seen if np.hypot(p[1].x - last.x, p[1].y - last.y) <= s.track_jump),
                          key=lambda p: np.hypot(p[1].x - last.x, p[1].y - last.y))
        if not seen:
            return None
        return seen[0][1]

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

    async def _claude_grasp(self) -> str:
        """Grasp with grasp.mode: claude. Claude runs on the laptop (tools/claude_pilot.py), which fetches each step
        (pilot_observation: the joints, their limits, the kinematics, the wrist and base pictures) from
        /api/pilot/observation and answers with the joint targets to go to next (/api/pilot/action, the signal
        "pilot_action"). The arm moves there, the pictures settle, and the next step is published. Ends when Claude
        says it is done, or the operator presses Grasp done: Verify. No time limit: the operator watches it."""
        c = self.cfg.grasp.claude
        attempt = f"{time.strftime('%Y%m%d-%H%M%S')}-{self.request.attempts}"
        self.take("pilot_action")   # an answer left over from an earlier attempt
        step = 0
        try:
            while True:
                await asyncio.sleep(c.settle_s)   # let the arm and the pictures settle after the last move
                self.pilot_observation = await asyncio.to_thread(self._pilot_observation, attempt, step)
                self.detail = (f"Claude grasp (attempt {self.request.attempts}), step {step}: waiting for Claude on "
                               "the laptop (python3 tools/claude_pilot.py)…")
                while True:
                    if self.take("grasped"):
                        return "VERIFY"
                    action = self.take("pilot_action")
                    if action is not None and action.get("attempt") == attempt and action.get("step") == step:
                        break
                    await asyncio.sleep(0.05)
                targets = {j: float(action["joints"][j]) for j in JOINTS if j in action["joints"]}
                done = bool(action.get("done"))
                self.say(f"Claude step {step}: " + ", ".join(f"{j} {v:.1f}" for j, v in targets.items())
                         + (" - done" if done else ""))
                if targets:
                    await self._step_to(targets, c.speed_dps)
                self._watch_gripper(self.arm.target["gripper"])
                if done:
                    return "VERIFY"
                step += 1
        finally:
            self.pilot_observation = None

    def _pilot_observation(self, attempt: str, step: int) -> dict:
        """One step of the Claude grasp as the laptop's pilot gets it: the measured joints and their limits, where
        that puts the gripper (kinematics.py) and how +5° on each joint would move it, both pictures (JPEG, base64)
        and the facts about the robot the pilot tells Claude."""
        c, joints = self.cfg.grasp.claude, dict(self.arm.pos)
        here = kinematics.gripper(joints)
        reach, height, pitch = kinematics.plane(joints)
        per_5deg = {}
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"):
            moved = {**joints, j: joints[j] + 5.0}
            dx, dy, dz = (kinematics.gripper(moved) - here) * 100
            per_5deg[j] = {"x_cm": round(dx, 2), "y_cm": round(dy, 2), "z_cm": round(dz, 2),
                           "pitch_deg": round(kinematics.plane(moved)[2] - pitch, 1)}

        def picture(camera) -> str | None:
            frame = camera.read()
            if frame is None:
                return None
            h, w = frame.shape[:2]
            if w > c.image_width:
                frame = cv2.resize(frame, (c.image_width, round(h * c.image_width / w)), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return base64.b64encode(jpeg.tobytes()).decode() if ok else None

        s = self.cfg.grasp.script
        return {
            "attempt": attempt, "step": step,
            "joints": {j: round(joints[j], 1) for j in JOINTS},
            "limits": {j: [round(lo, 1), round(hi, 1)] for j, (lo, hi) in self.arm.limits.items()},
            "kinematics": {"gripper_cm": {"x": round(here[0] * 100, 1), "y": round(here[1] * 100, 1),
                                          "z": round(here[2] * 100, 1)},
                           "reach_cm": round(reach * 100, 1), "height_cm": round(height * 100, 1),
                           "pitch_deg": round(pitch, 1), "per_plus_5_deg": per_5deg},
            "wrist_jpeg": picture(self.wrist), "base_jpeg": picture(self.base),
            "context": {"wrist_hfov_deg": self.cfg.cameras.wrist.hfov_deg,
                        "base_hfov_deg": self.cfg.cameras.base.hfov_deg,
                        "wrist_pan_sign": self.cfg.check.pan_sign,
                        "cube_between_jaws": {k: float(v) for k, v in s.target.items()},
                        "cube_between_jaws_pitch_deg": float(s.pitch_deg),
                        "min_jaw_height_cm": round(s.min_height_m * 100, 1),
                        "speed_dps": c.speed_dps},
        }

    async def _scripted_grasp(self, last: Look | None = None, phase: str = "Scripted grasp") -> str:
        """Grasp with no learned model (grasp.mode: scripted, or after the ACT policy in a hybrid grasp): the
        approach (_approach), then close and lift. last: where the cube was last seen, to go on following it."""
        s = self.cfg.grasp.script
        self.view["target"] = (s.target.x, s.target.y, s.target.size)
        outcome = await self._approach(last, phase)
        if outcome not in ("close", "operator"):
            return outcome
        return await self._close_and_lift(by_operator=outcome == "operator")

    async def _approach(self, last: Look | None = None, phase: str = "Scripted grasp") -> str:
        """The scripted approach. Starting where the arm is (Check's survey pose with the cube centred, or wherever
        the ACT policy brought it), open the gripper, then look and make one small move at a time
        (grasp.servo_step) until the cube sits in the wrist picture where it sits between the jaws
        (grasp.script.target). Returns "close" then, "operator" if the operator pressed Grasp done, or the next
        state if it has to give up. last: where the cube was last seen (by the ACT phase of a hybrid grasp)."""
        s, attempt = self.cfg.grasp.script, self.request.attempts
        await self.arm.goto({"gripper": s.open_pct})
        start, misses, grown = None, 0, 0.0
        self.view["jaws_y"] = s.jaws_y
        for step in range(1, s.max_steps + 1):
            if self.take("grasped"):
                self.say("operator says the gripper is around the cube")
                return "operator"
            await asyncio.sleep(s.settle_s)  # let the arm and the picture settle after the last move
            look = await self._look(last)
            if look is None:
                misses += 1
                if misses < 4:
                    continue
                # Vanished right by the jaws (gone behind them, or grown most of the way): most likely between them.
                behind = last is not None and last.y + last.size / 2 >= s.jaws_y
                if behind or grown >= s.fine_after:
                    where = (f"its box reached {(last.y + last.size / 2) * 100:.0f}% down the picture, behind the jaws"
                             if behind else f"{grown * 100:.0f}% of the way in")
                    self.say(f"lost sight of the cube ({where}) - it is probably between the jaws: closing")
                    return "close"
                self.say("lost sight of the cube on the way in - looking for it again")
                return "CHECK"
            misses, last = 0, look
            start = start or Start(look, *kinematics.plane(self.arm.pos)[1:])
            grown = progress(look, start, s.target)
            try:
                pose, why = servo_step(self.arm.pos, look, start, s, self.cfg.check.pan_sign,
                                       self.cfg.cameras.wrist.hfov_deg)
            except ValueError as e:
                return self._give_up(f"{e} - move the cube closer")
            self.detail = f"{phase} (attempt {attempt}), step {step} of at most {s.max_steps}: {why}."
            if pose is None:
                self.say(f"{why} after {step} step(s) - closing the gripper")
                return "close"
            await self._step_to(pose, s.speed_dps)
        self.say(f"the cube was not between the jaws after {s.max_steps} steps - looking for it again")
        return "CHECK"

    async def _close_and_lift(self, by_operator: bool) -> str:
        """The end of the scripted grasp: push the open jaws on around the cube, close them, lift."""
        s = self.cfg.grasp.script
        reach, height, pitch = kinematics.plane(self.arm.pos)
        down = np.radians(pitch)  # the cube looks right a little before the jaws are around it: push on a bit
        # ... and, when the camera lined the cube up, at least down to the height demonstrations close at (5-7 cm): at
        # a shallow angle the cube can sit in the picture where it sits between the jaws while the jaws are still
        # well above it. Not when the operator said the jaws are around it: they may be pressed with the arm still
        # in the survey pose, 23 cm up, and that would lunge 30 cm forward and down onto the table.
        close_h = getattr(s, "close_height_m", 0.062)
        push = s.final_push_m if by_operator else max(s.final_push_m, (height - close_h) / max(np.sin(down), 0.3))
        pushed = kinematics.solve(self.arm.pos, reach + push * np.cos(down),
                                  max(s.min_height_m, height - push * np.sin(down)), pitch)
        if pushed is not None:
            self.detail = f"Pushing the open jaws {push * 100:.1f} cm further, around the cube."
            await self._step_to(pushed, s.speed_dps / 2)
        self.detail = "Closing the gripper on the cube."
        await self.arm.goto({"gripper": s.squeeze_pct})
        self._watch_gripper(s.squeeze_pct)
        await asyncio.sleep(s.squeeze_s)
        reach, height, pitch = kinematics.plane(self.arm.pos)
        if (lifted := kinematics.solve(self.arm.pos, reach, height + s.lift_m, pitch)) is not None:
            self.detail = f"Lifting the cube {s.lift_m * 100:.0f} cm."
            try:
                await self.arm.goto(lifted, s.speed_dps)
            except ArmError as e:
                # Stretched out, the shoulder and elbow sag 3-4° short of a lift (as in every "did not reach its
                # target" in the logs: shoulder_lift +3.0..4.1°, elbow_flex +2.2..2.8°), just past the arm's 3°
                # tolerance: up is up enough for Verify to look. Much further off is something else: stop.
                off = max(abs(self.arm.pos[j] - lifted[j]) for j in lifted if j != "gripper")
                if "did not reach its target" not in str(e) or off > s.lift_short_ok_deg:
                    raise
                self.say(f"lifting the cube fell a little short ({e}) - going on")
        self.arm.hold()
        return "VERIFY"

    async def _demonstrate(self) -> str:
        """Grasp during a recording session, as LeLab records: the leader arm drives and the motion is recorded.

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

        session.set_phase("syncing")
        while True:  # 1
            leader = await asyncio.to_thread(session.leader_pose)
            gap = {j: leader[j] - self.arm.pos[j] for j in BODY}
            worst = max(gap, key=lambda j: abs(gap[j]))
            if abs(gap[worst]) < 12:
                break
            self.detail = (f"Episode {number}: bring the leader arm to the follower's pose - {worst} is "
                           f"{gap[worst]:+.0f}° off. Recording starts by itself when they match.")
            await asyncio.sleep(0.1)

        for stale in ("end_recording", "rerecord"):  # presses meant for an earlier phase
            self.take(stale)
        # DART: a perturbed take sends the follower leader + smooth noise, but saves the clean leader pose
        # as the action, so the dataset holds "drifted state -> what the human meant" pairs (see dart.py).
        noise = dart.Perturbation(self.cfg.dart) if random.random() < s["dart_fraction"] else None
        session.set_phase("recording")
        self.say(f"recording episode {number}{' (perturbed)' if noise else ''}: grasp the cup, lift it a little, "
                 "hold still, then End Episode")
        frames, outcome, last = 0, None, time.monotonic()
        while outcome is None:  # 2
            tick = time.monotonic()
            elapsed = tick - session.phase_started
            action = self.arm.clamp(await asyncio.to_thread(session.leader_pose))  # the label: human intent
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
                               f"{s['episode_time_s']} s, {frames} frames. Grasp, lift, hold still, End Episode.")
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))

        seconds = time.monotonic() - session.phase_started
        if outcome == "save" and frames > 0:
            session.set_phase("saving")
            self.detail = f"Saving episode {number}…"
            total = await asyncio.to_thread(session.save, noise is not None)
            self.say(f"episode {number} saved ({frames} frames, {seconds:.1f} s{', perturbed' if noise else ''}); "
                     f"{s['dataset']} has {total} episodes")
        else:
            session.discard()
            why = {"save": "no wrist frames arrived", "rerecord": "operator pressed Re-record",
                   "timeout": f"the {s['episode_time_s']} s episode time ran out"}[outcome]
            self.say(f"episode {number} discarded ({why}) - it will be recorded again")

        done = session.saved >= s["num_episodes"]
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
        cfg = self.cfg.verify
        self.detail = "Lifting the cup in front of the wrist camera to check the grasp."
        await self.arm.goto(self.pose("survey", pan=self.arm.pos["shoulder_pan"], gripper=False))
        if self.verifier is None:
            self.detail = ("Grasp-verification model not trained yet: is the yogurt in the gripper? "
                           "Press Held or Not held.")
            while (held := self.take("held")) is None:
                await asyncio.sleep(0.1)
            p = 1.0 if held else 0.0
        else:
            scores, started = [], time.monotonic()
            while time.monotonic() - started < cfg.window_s:
                if (frame := self.wrist.read()) is not None:
                    scores.append(await asyncio.to_thread(self.verifier.prob, frame))
                    self.view["held_p"] = sum(scores) / len(scores)
                await asyncio.sleep(0.05)
            p = sum(scores) / len(scores) if scores else 0.0
            held = p >= cfg.threshold
        gripper = self.arm.pos["gripper"]
        if self.autopilot.enabled or self.request.autopilot:
            # Two judges; verify.autopilot_judge picks which one decides, and each attempt records both.
            # gripper: lifted to the Verify pose, the gripper itself tells: stopped part-closed (5-17 %) = something is
            # between the jaws; closed (~1 %) = nothing. model: P(held) from grasp_verify on the gripper box.
            gripper_says, model_says = 5.0 <= gripper <= 17.0, held
            judge = "model" if cfg.get("autopilot_judge", "gripper") == "model" and self.verifier is not None \
                else "gripper"
            held = model_says if judge == "model" else gripper_says
            if gripper_says != model_says:
                self.say(f"verify judges disagree: P(held) = {p:.2f} says {'held' if model_says else 'empty'}, "
                         f"gripper at {gripper:.0f}% says {'held' if gripper_says else 'empty'} - {judge} decides")
            if self.recorder is not None:
                self._attempt_done(bool(held), p_held=round(float(p), 3), gripper=round(gripper, 1), judge=judge,
                                   model_says=bool(model_says), gripper_says=bool(gripper_says))
        elif self.recorder is not None:
            self._attempt_done(bool(held), p_held=round(float(p), 3), gripper=round(gripper, 1))
        if held:
            self.say(f"yogurt is in the gripper (P(held) = {p:.2f})")
            return "PLACE" if self.autopilot.enabled or self.request.autopilot else "HANDOFF"

        self.say(f"grasp failed (P(held) = {p:.2f}, need {cfg.threshold:.2f}) - looking for the cup again")
        return "CHECK"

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
        await self.arm.goto({"shoulder_pan": pan})
        await self.arm.goto(self.pose("handoff", pan=pan, gripper=False))
        self.talk("offer_other" if request.target_role == "other" else "offer_requester")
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
                await self.arm.goto({"gripper": self.cfg.poses.survey.gripper})
                await asyncio.sleep(cfg.release_wait_s)
                return "RETURN"
            await asyncio.sleep(0.05)
        self.say(f"nobody took the yogurt in {cfg.timeout_s} s - putting it back")
        # Without the grasp pose it cannot be put back (_put_back holds it in Safe Stop): ask once more instead.
        self.talk("not_taken" if request.grasp_pose is not None else "remind")
        return await self._put_back()

    async def _put_back(self) -> str:
        request = self.request
        if request.grasp_pose is None:
            self.say("I do not know where the cup stood (the grasp was done by hand): holding it - "
                     "take the cup, then press Return")
            return "SAFE_STOP"
        pan = request.grasp_pose["shoulder_pan"]
        self.detail = "Carrying the yogurt back to where it was picked up."
        await self.arm.goto(self.pose("survey", pan=pan, gripper=False))
        await self.arm.goto({j: request.grasp_pose[j] for j in BODY})
        await self.arm.goto({"gripper": self.cfg.poses.survey.gripper})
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
        await self.arm.goto({"gripper": self.cfg.poses.survey.gripper})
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
        await asyncio.Event().wait()  # until the operator picks a state

    async def _killed(self) -> str:
        await asyncio.Event().wait()  # until the operator reconnects
