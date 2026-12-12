"""The few tests that guard what must not break: servo safety, direction of sound, the state flow, the login."""

import asyncio
import base64
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from yogurt import config, fsm, vision
from yogurt.app import make_app
from yogurt.arm import Arm, ArmError, joint_limits
from yogurt.audio import Mic, delay_to_bearing, stereo_delay
from yogurt.parse import LAYOUT_EXAMPLES, Command, Layout, plan_recipe, read_layout


class NoCamera:
    frame, stamp, error = None, 0.0, "no camera in tests"

    def open(self): ...
    def close(self): ...
    def read(self, max_age_s=1.0): ...


def make_brain(monkeypatch) -> fsm.Brain:
    cfg = config.load("laptop")
    cfg.arm["port"] = "sim"
    cfg.arm.update(speed_dps=2000, max_speed_dps=2000, gripper_speed=2000, max_lead_deg=400,  # a fast simulated arm
                   carry_speed_dps=2000, carry_accel_dps2=1e6)
    cfg.pour["tilt_speed_dps"] = 2000
    cfg.arm["glide_accel_dps2"] = 1e6
    # no trained models: the operator's buttons stand in for them
    cfg.models.update({name: "models/none" for name in cfg.models if name != "act_device"})
    monkeypatch.setattr(fsm, "parse_command",
                        lambda text, models, drinks: Command(text, "drink", "speaker", "me", "latte"))
    monkeypatch.setattr(fsm, "parse_layout",   # "milk on the left, then coffee"
                        lambda text, models: Layout(text, [("milk", "left"), ("coffee", "next")]))
    monkeypatch.setattr(fsm.audio, "Transcriber", lambda cfg: SimpleNamespace(model=None, error=None))
    mic = Mic(cfg)
    monkeypatch.setattr(mic, "open", lambda: None)
    brain = fsm.Brain(cfg, Arm(cfg), mic, NoCamera(), NoCamera())
    brain.connect()
    return brain


async def reach(brain: fsm.Brain, state: str) -> None:
    for _ in range(400):
        if brain.state == state:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"stuck in {brain.state} ({brain.detail}), expected {state}")


def test_joint_limits_come_from_the_calibration():
    calibration = {j: {"range_min": 916, "range_max": 3558} for j in ("shoulder_pan", "shoulder_lift", "elbow_flex",
                                                                    "wrist_flex", "wrist_roll")}
    low, high = joint_limits(calibration, margin_deg=3)["shoulder_pan"]
    assert high == pytest.approx(116.13 - 3, abs=0.01) and low == -high


def test_arm_never_jumps_overshoots_or_pushes_against_an_obstacle():
    cfg = config.load("laptop")
    cfg.arm["port"] = "sim"
    arm = Arm(cfg)
    arm.torque = True
    arm.set_target({"shoulder_pan": 500.0, "gripper": 150.0}, speed=9999)  # absurd request
    assert arm.target["shoulder_pan"] == arm.limits["shoulder_pan"][1] and arm.target["gripper"] == 100.0
    assert arm.speed == cfg.arm.max_speed_dps
    arm._step(1 / 30)
    assert arm.cmd["shoulder_pan"] == pytest.approx(cfg.arm.max_speed_dps / 30)  # one tick of travel, not a jump
    for _ in range(300):  # the arm is blocked: its measured position never changes
        arm._step(1 / 30)
    assert arm.cmd["shoulder_pan"] == pytest.approx(arm.pos["shoulder_pan"] + cfg.arm.max_lead_deg)
    # A joint found resting beyond the soft range (on its end stop) is held there, then only moves inwards.
    arm.pos["wrist_flex"] = arm.cmd["wrist_flex"] = arm.target["wrist_flex"] = 102.5
    arm._step(1 / 30)
    assert arm.cmd["wrist_flex"] == 102.5
    arm.set_target({"wrist_flex": 150.0})
    arm._step(1 / 30)
    assert arm.cmd["wrist_flex"] < 102.5


def test_a_held_cup_stays_upright_and_is_never_tipped_to_reach_a_pose():
    cfg = config.load("laptop")
    cfg.arm["port"] = "sim"
    arm = Arm(cfg)
    arm.torque = True
    start = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 20.0, "wrist_flex": 15.0, "wrist_roll": -90.0}
    arm.cmd.update(start), arm.pos.update(start), arm.target.update(start)
    arm.lock_roll(arm.cmd["wrist_roll"])
    arm.lock_pitch(arm.pitch())   # 5° down
    # A taught pose (and a policy action) asks for its own wrist_flex and wrist_roll: both are overridden.
    arm.set_target({"shoulder_pan": 60.0, "shoulder_lift": 10.0, "elbow_flex": -40.0, "wrist_flex": 90.0,
                    "wrist_roll": 0.0}, speed=9999)
    pitches, speeds, last = [], [], dict(arm.cmd)
    for _ in range(300):
        arm._step(1 / 30)
        arm.pos.update(arm.cmd)
        pitches.append(arm.pitch())
        speeds.append(max(abs(arm.cmd[j] - last[j]) * 30 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex")))
        last = dict(arm.cmd)
    assert arm.cmd["shoulder_pan"] == 60.0 and arm.cmd["wrist_roll"] == -90.0
    assert max(abs(p - 5.0) for p in pitches) < 1e-6
    assert max(speeds) <= cfg.arm.carry_speed_dps + 1e-6 and speeds[0] <= cfg.arm.carry_accel_dps2 / 30 + 1e-6
    # Where wrist_flex cannot keep the pitch, the move is refused rather than the cup tipped.
    with pytest.raises(ArmError, match="cannot keep the cup level"):
        arm.set_target({"shoulder_lift": -90.0, "elbow_flex": -90.0})
    assert arm.target["shoulder_lift"] == 10.0


def test_voice_direction_from_the_two_microphones():
    sound = np.random.default_rng(0).standard_normal(4000)
    right, left_later = sound[100:2980], sound[97:2977]  # reaches the left microphone 3 samples later
    delay = stereo_delay(left_later, right, 48000, 0.06 / 343)
    assert delay * 48000 == pytest.approx(3, abs=0.2)
    assert delay_to_bearing(delay, 0.06) == pytest.approx(20.9, abs=1.5)        # so the voice is on the right
    assert delay_to_bearing(stereo_delay(right, left_later, 48000, 0.06 / 343), 0.06) < -15


def test_a_face_keeps_its_number_while_the_camera_turns_away_and_back(monkeypatch):
    """The base camera turns with shoulder_pan: people stay where they are while the picture moves, and are
    recognised by what they look like when the camera comes back to them."""
    clock = [100.0]
    monkeypatch.setattr(vision.time, "monotonic", lambda: clock[0])
    tracker = vision.FaceTracker(hfov_deg=60, forget_s=300, same_face=0.36)
    frame, seen = np.zeros((480, 640, 3), np.uint8), []

    def detect(small):  # YuNet stand-in: a 40 px face per person (at DETECT_WIDTH = the frame width)
        rows = [[x - 20, 220, 40, 40, x - 8, 232, x + 8, 232, x, 240, x - 6, 250, x + 6, 250, who] for x, who in seen]
        return 1, np.array(rows, np.float32) if rows else None
    tracker.detector = SimpleNamespace(setInputSize=lambda size: None, detect=detect)
    # SFace stand-in: each person ("who", carried in the score column) has their own look
    tracker.recognizer = SimpleNamespace(alignCrop=lambda image, row: row,
                                         feature=lambda row: np.eye(128, dtype=np.float32)[[int(row[14])]])

    def look(pan, *people, wait=0.1):  # camera axis at `pan`; people = (who, where they stand as a pan)
        clock[0] += wait
        seen[:] = [(vision.column_for(p - pan, 640, 60), who) for who, p in people if abs(p - pan) < 28]
        tracker.update(frame, lambda bearing: pan + bearing)
        return [(f.id, round(f.pan)) for f in tracker.visible()]

    ann, bo, cy = (7, -10), (8, 10), (9, 40)
    assert look(0, ann, bo) == [(1, -10), (2, 10)]
    for pan in (6, 12, 6, 0):                # each turn moves them more than a face width in the picture
        assert look(pan, ann, bo) == [(1, -10), (2, 10)]
    assert look(90, ann, bo, wait=60) == []  # a minute looking elsewhere (at the cup) ...
    assert look(0, ann, bo) == [(1, -10), (2, 10)]  # ... and back: still #1 and #2, not new people
    assert look(30, ann, bo, cy, wait=1) == [(2, 10), (3, 40)]  # a newcomer gets a new number
    assert look(0, (9, -10), wait=60) == [(3, -10)]  # in Ann's old spot, but it is Cy: still #3
    assert look(0, (7, 15), wait=60) == [(1, 15)]    # Ann, back somewhere else: #1 again


class TickingCamera:
    """A wrist camera delivering a new (blank) frame 30 times a second."""
    error = None

    def open(self): ...
    def close(self): ...

    @property
    def stamp(self):
        return int(time.monotonic() * 30) / 30

    def read(self, max_age_s=1.0):
        return np.zeros((360, 640, 3), np.uint8)


@pytest.mark.parametrize("cup_pan", [3.0, -60.0])
def test_check_sweeps_from_where_it_starts_and_looks_at_each_frame_once(monkeypatch, cup_pan):
    """Check looks from the moment the survey pose is reached: a cup right there is found without turning away;
    one on the far side is found after the near end, on the way to the other end. No frame is looked at twice."""
    async def scenario():
        brain = make_brain(monkeypatch)
        brain.cfg.check.update(pan_min_deg=-90, pan_max_deg=90, sweep_speed_dps=60)
        brain.wrist, looked, pans = TickingCamera(), [], []

        class Detector:  # sees the cup centred in the picture while the arm points within 5 degrees of it
            def detect(self, frame, min_score):
                looked.append(brain.wrist.stamp)
                pan = brain.arm.pos["shoulder_pan"]
                return [vision.Detection((300, 150, 340, 210), 0.9, "yogurt")] if abs(pan - cup_pan) < 5 else []

        brain.detector = Detector()
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        brain.go("CHECK")   # no recipe: Check sweeps for any cup
        await reach(brain, "CHECK")
        while brain.state == "CHECK":
            pans.append(brain.arm.pos["shoulder_pan"])
            await asyncio.sleep(0.02)
        assert brain.state == "GRASP", brain.events[0]
        assert abs(brain.request.yogurt_pan - cup_pan) < 5
        if cup_pan == 3.0:
            assert min(pans) > -10            # found where it started: no turn to the start of the range first
        else:
            assert max(pans) > 85             # it starts near 0, a hair nearer +90: that end first, then back across
        assert len(looked) == len(set(looked)), "a frame was looked at twice"
        runner.cancel()

    asyncio.run(scenario())


@pytest.mark.parametrize("trigger", ["size", "time"])
def test_hybrid_grasp_runs_the_policy_then_hands_over_to_the_scripted_grasp(monkeypatch, trigger):
    """grasp.mode: hybrid. The ACT policy drives first, from the survey pose, while the detector follows the cube;
    once the cube has grown handoff_at of the way to its grasp size (or the policy's time is up, the cube not having
    grown), the scripted grasp takes over from there, lines the cube up, closes and lifts; the policy stops."""
    async def scenario():
        brain = make_brain(monkeypatch)
        brain.wrist = TickingCamera()
        brain.cfg.grasp.update(mode="hybrid")
        brain.cfg.grasp.hybrid.update(handoff_at=0.5, duration_s=0.6 if trigger == "time" else 10)
        brain.cfg.grasp.script.update(settle_s=0.0, speed_dps=300)   # the simulated arm: no need to wait
        looks, acts, phases = [], [], []

        class Detector:  # once grasping, the cup looks bigger every time (the gripper closes in) ...
            def detect(self, frame, min_score):
                growing = brain.state == "GRASP" and (trigger == "size" or not brain._act_driving)
                if growing:
                    looks.append("act" if brain._act_driving else "script")
                # 0.10, 0.1125, ... of 360 px; faster once the script drives (it steps in until the cube is big)
                size = 36 + 4.5 * sum(1 for p in looks if p == "act") + 12 * sum(1 for p in looks if p != "act")
                # ... and lower in the picture, where the approach wants it at that size (as a real cup comes)
                y = 180 + (0.80 * 360 - 180) * min(1.0, (size - 36) / (0.28 * 360 - 36))
                if brain.state == "GRASP":
                    phases.append("act" if brain._act_driving else "script")
                return [vision.Detection((320 - size / 2, y - size / 2, 320 + size / 2, y + size / 2), 0.9,
                                         "yogurt")]

        class Policy:
            chunk, replans, steps, resets, uses_cube, relative_pan = 100, 1, 30, 0, False, False

            def reset(self, survey=None, pan=None):
                self.resets += 1

            def act(self, frame, joints):
                acts.append(time.monotonic())
                return {**joints, "gripper": 90.0}

        brain.detector, brain.policy = Detector(), Policy()
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        brain.go("CHECK")   # no recipe: Check sweeps for any cup
        await reach(brain, "GRASP")
        await reach(brain, "VERIFY")
        messages = [e["message"] for e in brain.events]
        assert brain.policy.resets == 1 and acts, "the ACT policy never ran"
        handing = [m for m in messages if "handing over to the scripted grasp" in m]
        assert handing, messages[-12:]
        assert ("grown" if trigger == "size" else "s are up") in handing[0], handing[0]
        assert phases.index("script") > phases.index("act"), "the policy did not drive first"
        assert "act" not in phases[phases.index("script"):], "the policy drove after the handover"
        assert any("closing the gripper" in m for m in messages), messages[-8:]
        runner.cancel()

    asyncio.run(scenario())


@pytest.mark.parametrize("sag", [0.0, 3.5, 10.0])
def test_scripted_grasp_keeps_the_cube_when_the_jaws_hide_it(monkeypatch, sag):
    """As the jaws come in front of the cube the detector's score falls (0.25 here, under check.confidence), then it
    sees nothing. The approach keeps following the weak box near where the cube was, and once the cube has gone
    behind the jaws (its box past jaws_y), losing it means it is between them: close, not look for it again.
    sag: the lift after closing ends this many degrees short (the real arm, stretched out: 3-4°): fine up to
    grasp.script.lift_short_ok_deg, Safe Stop beyond."""
    async def scenario():
        brain = make_brain(monkeypatch)
        goto = brain.arm.goto

        async def sagging_goto(pose, speed=None):
            if sag and brain.detail.startswith("Lifting the cube"):
                await goto({**pose, "shoulder_lift": pose["shoulder_lift"] + sag}, speed)
                raise fsm.ArmError(f"arm did not reach its target (blocked?) - error per joint {sag}")
            await goto(pose, speed)

        brain.arm.goto = sagging_goto
        brain.wrist = TickingCamera()
        brain.cfg.grasp.script.update(settle_s=0.0, jaws_y=0.85, track_confidence=0.2)
        looks = []

        class Detector:
            def detect(self, frame, min_score):
                if brain.state != "GRASP":   # Check: the cup straight ahead
                    return [vision.Detection((300, 160, 340, 220), 0.9, "yogurt")]
                n = len(looks)
                looks.append(min_score)
                x, y, size = 0.45 * 640, (0.57 + 0.04 * n) * 360, (0.12 + 0.015 * n) * 360   # down and nearer
                bottom = (y + size / 2) / 360
                score = 0.9 if bottom < 0.85 else 0.25 if bottom < 0.9 else 0.0
                box = (x - size / 2, y - size / 2, x + size / 2, y + size / 2)
                return [vision.Detection(box, score, "yogurt")] if score >= min_score else []

        brain.detector = Detector()
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        brain.go("CHECK")   # no recipe: Check sweeps for any cup
        await reach(brain, "GRASP")
        while brain.state == "GRASP":
            await asyncio.sleep(0.02)
        if sag > brain.cfg.grasp.script.lift_short_ok_deg:
            assert brain.state == "SAFE_STOP", brain.state
            runner.cancel()
            return
        assert brain.state == "VERIFY", [e["message"] for e in brain.events][-4:]
        assert not sag or any("fell a little short" in e["message"] for e in brain.events)
        assert looks[0] == brain.cfg.check.confidence and min(looks) == 0.2   # weak boxes only once following
        assert any("behind the jaws" in e["message"] for e in brain.events)
        runner.cancel()

    asyncio.run(scenario())


def test_a_shoulder_sagging_under_a_held_cup_still_counts_as_arrived(monkeypatch):
    """Lifting a held cup, the shoulder stops 5.6° short (Verify, 2026-12-12): not "did not reach its target"."""
    async def scenario():
        arm = make_brain(monkeypatch).arm
        read = arm.bus.read_positions

        def sagging():
            pos = read()
            return {**pos, "shoulder_lift": pos["shoulder_lift"] + 5.6}

        arm.bus.read_positions = sagging
        arm.lock_pitch(arm.pitch())   # holding a cup
        await arm.goto({"shoulder_lift": arm.pos["shoulder_lift"] + 10.0}, 100.0)

    asyncio.run(scenario())


def test_handoff_holds_still_until_the_hand_has_pulled_the_cup_away(monkeypatch):
    """After the gripper opens, the arm keeps the handoff pose while P(grabbed) is high (the person has the cup), and
    only retracts once it has been low for clear_s; at most clear_timeout_s."""
    async def scenario():
        brain = make_brain(monkeypatch)
        brain.wrist = TickingCamera()
        cfg = brain.cfg.handoff
        cfg.update(clear_s=0.3, clear_timeout_s=5.0)
        began, hand_away_at = time.monotonic(), 1.0   # the hand pulls the cup away 1 s in
        brain.grab_model = SimpleNamespace(prob=lambda frame: 0.9 if time.monotonic() - began < hand_away_at else 0.1)
        await brain._hold_until_hand_away(cfg)
        waited = time.monotonic() - began
        assert hand_away_at + cfg.clear_s <= waited < 2.0, waited
        brain.grab_model = SimpleNamespace(prob=lambda frame: 0.9)   # never pulled away: gives up, never hangs
        cfg.clear_timeout_s = 0.5
        began = time.monotonic()
        await brain._hold_until_hand_away(cfg)
        assert 0.5 <= time.monotonic() - began < 1.5

    asyncio.run(scenario())


def test_a_move_without_a_cup_glides_instead_of_starting_and_stopping_dead(monkeypatch):
    """goto() with nothing held ramps the leading joint up and down at arm.glide_accel_dps2 (a 40° move at 100°/s with
    100°/s² takes about 1.3 s, not 0.4 s), the joints arrive together, and streamed targets never glide."""
    async def scenario():
        arm = make_brain(monkeypatch).arm
        arm.settings["glide_accel_dps2"] = 100.0
        start = dict(arm.cmd)
        began = time.monotonic()
        lift, elbow = start["shoulder_lift"] + 40.0, start["elbow_flex"] - 20.0
        await arm.goto({"shoulder_lift": lift, "elbow_flex": elbow}, 100.0)
        took = time.monotonic() - began
        assert 1.0 < took < 2.5, took
        assert arm.cmd["shoulder_lift"] == pytest.approx(lift) and arm.cmd["elbow_flex"] == pytest.approx(elbow)
        assert not arm.glide
        arm.set_target({"shoulder_lift": start["shoulder_lift"]}, 100.0)   # streamed: straight there at speed
        assert not arm.glide

    asyncio.run(scenario())


def test_scripted_verify_passes_a_cup_filling_the_gripper_box_and_never_uses_the_cube_model(monkeypatch):
    """The held-cup picture is a white wall in the gripper box (56 % white). Scripted verify (the default) passes it
    without loading or asking the grasp-verify model, which was trained on a cube and scores cups 0.1-0.5; chosen as
    the method, that model fails the same picture."""
    async def scenario(mode):
        brain = make_brain(monkeypatch)
        brain.cfg.verify["mode"] = mode
        calls = []
        brain.verifier = None if mode == "scripted" else SimpleNamespace(prob=lambda frame: calls.append(1) or 0.2)
        brain.wrist = TickingCamera()
        brain.wrist.read = lambda max_age_s=1.0: np.full((360, 640, 3), 235, np.uint8)
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        brain.go("VERIFY")
        await reach(brain, "HANDOFF" if mode == "scripted" else "CHECK")
        assert bool(calls) == (mode == "model")
        runner.cancel()

    assert brain_default_verify_is_scripted()
    asyncio.run(scenario("scripted"))
    asyncio.run(scenario("model"))


def brain_default_verify_is_scripted() -> bool:
    return config.load("laptop").verify.mode == "scripted"


def test_centring_follows_the_cup_survey_put_there_not_a_neighbour_nearer_the_centre(monkeypatch):
    """Two cups at pans 10 and 25; the arm faces 17, where the one at 10 is nearer the centre line. Told to centre on
    the cup at 25 it turns to 25, not to 10."""
    async def scenario():
        brain = make_brain(monkeypatch)
        brain.wrist = TickingCamera()
        sign, cups = brain.cfg.check.pan_sign, [10.0, 25.0]

        class Detector:
            def detect(self, frame, min_score):
                here, out = brain.arm.pos["shoulder_pan"], []
                for world in cups:
                    x = brain.wrist_lens.column(sign * (world - here), 640)
                    if 0 < x < 640:
                        out.append(vision.Detection((x - 20, 150, x + 20, 250), 0.9, "yogurt"))
                return out

        brain.detector = Detector()
        await brain.arm.goto({"shoulder_pan": 17.0})
        assert await brain._centre(near_pan=25.0)
        pan = brain.arm.pos["shoulder_pan"]   # turned towards 25 (not 10), until that cup is nearly centred
        assert pan > 17.0 and abs(brain.wrist_lens.column(sign * (25.0 - pan), 640) - 320) / 640 <= 0.05, pan

    asyncio.run(scenario())


def test_a_far_pour_goes_as_high_as_the_wrist_can_hold_the_cup_level_instead_of_safe_stop(monkeypatch):
    """45 cm out the cup cannot be held level 23.5 cm up (the wrist runs out): pour.height_slack_m lets it go lower,
    and without it that is the "cannot carry the cup level" Safe Stop."""
    from yogurt import kinematics

    async def scenario(slack):
        brain = make_brain(monkeypatch)
        arm = brain.arm
        await arm.goto({"shoulder_lift": -5.4, "elbow_flex": 86.4, "wrist_flex": -72.7})
        arm.lock_pitch(arm.pitch())
        await brain._move_cup(arm.pos["shoulder_pan"], 0.45, 0.235, "test", slack=slack)
        return kinematics.plane(arm.pos)

    reach, height, _ = asyncio.run(scenario(0.06))
    assert 0.44 < reach < 0.46 and 0.175 <= height < 0.235, (reach, height)
    with pytest.raises(ArmError, match="cannot carry the cup level"):
        asyncio.run(scenario(0.0))


def test_a_recipe_plan_puts_the_drink_in_the_cup_nobody_named_or_the_one_called_target():
    order = ["coffee", "chocolate", "milk", "sugar"]
    latte = {"coffee": "little", "milk": "lots", "chocolate": "none", "sugar": "none"}
    plan = plan_recipe(latte, ["milk", "coffee", "unknown"], order)
    assert plan.pours == [("coffee", "little", 1), ("milk", "lots", 0)] and plan.target == 2 and plan.target_guessed
    plan = plan_recipe(latte | {"sugar": "lots"}, ["target", "coffee", "milk", "unknown"], order)
    assert plan.target == 0 and not plan.target_guessed and plan.skipped == ["sugar"]
    assert "do not know which" in plan_recipe(latte, ["milk", "unknown", "unknown"], order)
    assert "is on the table" in plan_recipe({"chocolate": "lots"}, ["milk", "unknown"], order)
    assert "second or the third" in Layout("", [("milk", "left"), ("coffee", "middle")]).cups(4)
    assert Layout("", [("milk", "left"), ("coffee", "middle")]).cups(2) == "there is no middle cup among 2"


def test_full_request_then_safe_stop_and_kill(monkeypatch):
    async def scenario():
        brain = make_brain(monkeypatch)
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        # A latte: the robot asks which cup holds what; three cups, milk on the left, then coffee, the third is the
        # target. Coffee first (pour.order), then milk, then the drink is handed over.
        steps = [("command", "make me a latte", "ASK"), ("layout", "milk on the left, then coffee", "SURVEY"),
                 ("cups", [-30.0, 0.0, 30.0], "CHECK"), ("found", True, "GRASP"), ("grasped", True, "VERIFY"),
                 ("held", False, "CHECK"), ("found", True, "GRASP"), ("grasped", True, "VERIFY"),
                 ("held", True, "POUR")]
        for signal, value, state in steps:
            await asyncio.sleep(0.3)
            brain.signal(signal, value)
            await reach(brain, state)
        r = brain.request
        assert brain.scene.cups == ["milk", "coffee", "unknown"] and r.plan.target == 2 and r.attempts == 2
        over_target = 30.0 + brain.cfg.pour.pan_offset_deg   # the target cup's pan, turned on so the lip is over it
        assert brain.arm.pitch_lock is not None and brain.arm.cmd["shoulder_pan"] == pytest.approx(over_target, abs=0.5)
        # Safe Stop while the cup is tipped turns it back upright; resumed, the coffee is not poured again.
        for _ in range(100):
            if abs(brain.arm.cmd["wrist_roll"] - r.roll0) > 50:
                break
            await asyncio.sleep(0.02)
        brain.go("SAFE_STOP")
        await reach(brain, "SAFE_STOP")
        for _ in range(100):
            if brain.arm.cmd["wrist_roll"] == pytest.approx(r.roll0):
                break
            await asyncio.sleep(0.02)
        assert brain.arm.cmd["wrist_roll"] == pytest.approx(r.roll0) and r.done == ["coffee"]
        brain.go("POUR", "resumed")
        await reach(brain, "CHECK")   # Put back, then the milk
        assert r.step == 1 and brain.arm.pitch_lock is None and brain.arm.roll_lock is not None
        for signal, value, state in [("found", True, "GRASP"), ("grasped", True, "VERIFY"), ("held", True, "POUR"),
                                     ("poured", True, "CHECK"), ("found", True, "GRASP"),
                                     ("grasped", True, "VERIFY"), ("held", True, "HANDOFF")]:
            await asyncio.sleep(0.3)
            brain.signal(signal, value)
            await reach(brain, state)
        assert r.done == ["coffee", "milk"] and r.step == 2 and r.target_role == "requester"
        await asyncio.sleep(0.5)
        brain.signal("grabbed")
        await reach(brain, "IDLE")
        assert not brain.arm.carrying and brain.scene.layout is not None   # the layout is kept for the next order

        brain.go("HANDOFF")  # jumping straight there: no requester, nobody in view
        await reach(brain, "HANDOFF")
        await asyncio.sleep(0.5)
        assert brain.state == "HANDOFF", brain.events[0]
        brain.signal("grabbed")
        await reach(brain, "IDLE")

        brain.arm.set_target({"shoulder_pan": 60.0}, speed=5)   # a slow move in progress...
        brain.go("SAFE_STOP")                                    # ...is frozen at once, servos still on
        assert brain.arm.target == brain.arm.cmd and brain.arm.torque
        await reach(brain, "SAFE_STOP")
        brain.go("KILLED")
        assert not brain.arm.connected and not brain.arm.torque
        await reach(brain, "KILLED")
        with pytest.raises(Exception, match="Reconnect"):
            brain.go("IDLE")
        runner.cancel()

    asyncio.run(scenario())


def test_web_interface_requires_the_password(monkeypatch):
    async def scenario():
        brain = make_brain(monkeypatch)
        async with TestClient(TestServer(make_app(brain.cfg, brain))) as client:
            assert (await client.get("/api/status")).status == 401
            wrong = {"Authorization": "Basic " + base64.b64encode(b"gurt:nope").decode()}
            assert (await client.get("/api/status", headers=wrong)).status == 401
            right = {"Authorization": "Basic " + base64.b64encode(b"gurt:gurt").decode()}
            status = await client.get("/api/status", headers=right)
            assert status.status == 200 and (await status.json())["state"] == "SAFE_STOP"

    asyncio.run(scenario())


def test_wrist_classifiers_see_the_same_gripper_box_in_training_and_on_the_robot(tmp_path):
    import random

    import cv2

    from yogurt import vision
    from yogurt.train import classifier

    box = {"x": 0.5, "y": 0.7, "size": 0.6}
    assert vision.gripper_box_pixels(1280, 720, box) == (424, 288, 856, 720)        # pushed up to stay in the picture
    assert vision.gripper_box_pixels(640, 360, box) == (212, 144, 428, 360)         # fractions: any resolution
    assert vision.gripper_box_pixels(1280, 720, {"x": 0.0, "y": 0.0, "size": 2}) == (0, 0, 720, 720)

    picture = np.zeros((720, 1280, 3), np.uint8)
    picture[288:720, 424:856] = 255                                        # only the square is white
    file = tmp_path / "00000.jpg"
    cv2.imwrite(str(file), picture)
    trained = classifier.load_image(file, False, random.Random(0), box)
    assert trained.shape == (3, classifier.SIZE, classifier.SIZE) and trained.min() > 0.9

    seen = []

    class Model:
        width = height = classifier.SIZE
        meta = {"classes": ["not_grabbed", "grabbed"], "gripper_box": box}

        def run(self, rgb):
            seen.append(rgb)
            return [np.array([0.0, 1.0])]

    vision.Classifier(Model()).prob(picture)
    assert seen[0].min() > 230                                             # the robot cut out the same square


def test_wrist_faces_are_named_only_after_a_clearly_alike_recent_base_face():
    """A wrist face takes a base face's id only when alike enough, clearly ahead of the runner-up, seen recently,
    and not already taken by a more alike wrist face."""
    cfg = SimpleNamespace(same_face=0.36, margin=0.08, recent_s=30, min_size_px=60)
    tracker = vision.PixelFaceTracker(cfg)
    now = time.monotonic()
    axis = np.eye(128, dtype=np.float32)

    def look(*parts):   # a unit vector mixing a few base directions
        v = sum(w * axis[i] for i, w in parts)
        return v / np.linalg.norm(v)

    def base(id_, vec, seen_ago=1.0):
        return vision.Face(id_, (0, 0, 10, 10), 0.0, 0.0, 5.0, now - seen_ago, look=vec)

    known = [base(1, look((0, 1.0))), base(2, look((1, 1.0))), base(3, look((2, 1.0)), seen_ago=120)]
    faces = {
        10: look((0, 1.0), (5, 0.3)),            # clearly person 1
        11: look((0, 0.8), (5, 0.6)),            # also most like 1, but less: 1 is taken by 10
        12: look((0, 0.6), (1, 0.6), (6, 0.5)),  # alike to 1 and 2 equally: no clear winner
        13: look((2, 1.0)),                      # person 3, but 3 was last seen 2 minutes ago
    }
    for i, vec in faces.items():
        tracker.faces[i] = vision.PixelFace(i, (0, 0, 80, 80), now, look=vec)
    tracker._name(known, now)
    named = {i: f.base_id for i, f in tracker.faces.items()}
    assert named == {10: 1, 11: None, 12: None, 13: None}, named
    assert tracker.faces[10].candidates[0][0] == 1 and len(tracker.faces[10].candidates) == 2   # 3 is too old


def test_the_yogurt_detector_can_be_switched_from_the_ui(monkeypatch, tmp_path):
    """detectors() lists every detector file under models/ (a .hef or .onnx whose .json names a yogurt label), and
    use_detector() loads one; one that does not load leaves the previous one in use."""
    brain = make_brain(monkeypatch)
    for folder, suffix, meta in (("models/old", ".onnx", {"names": ["yogurt"]}),
                                 ("models/new", ".onnx", {"names": {"0": "yogurt"}}),
                                 ("models/chip", ".hef", {"names": ["yogurt"]}),          # no .onnx beside it
                                 ("models", ".onnx", {"classes": ["empty", "held"]})):    # not a detector
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        stem = "grasp_verify" if "classes" in meta else "yogurt_detector"
        (tmp_path / folder / (stem + suffix)).write_bytes(b"model")
        (tmp_path / folder / (stem + ".json")).write_text(json.dumps(meta))
    monkeypatch.setattr(fsm.config, "ROOT", tmp_path)

    class Model:
        hailo, width, height = False, 640, 640

        def __init__(self, path):
            if path.suffix == ".hef":
                raise RuntimeError("no AI HAT+ 2 here")
            self.path, self.meta = path, json.loads(path.with_suffix(".json").read_text())

    monkeypatch.setattr(fsm.infer, "load", Model)
    listed = brain.detectors()
    assert sorted(d["id"] for d in listed["detectors"]) == ["models/chip/yogurt_detector.hef",
                                                           "models/new/yogurt_detector.onnx",
                                                           "models/old/yogurt_detector.onnx"]
    assert brain.state == "SAFE_STOP"
    brain.use_detector("models/new/yogurt_detector.onnx")
    assert brain.detector.model.path.parent.name == "new" and brain.models["yogurt_detector"] == "ready"
    assert brain.detectors()["current"] == "models/new/yogurt_detector.onnx"
    with pytest.raises(RuntimeError, match="did not load"):
        brain.use_detector("models/chip/yogurt_detector.hef")
    assert brain.detector.model.path.parent.name == "new", "one that does not load must not replace one that does"
    assert brain.cfg.models.yogurt_detector == "models/new/yogurt_detector.onnx"
    with pytest.raises(ValueError):
        brain.use_detector("models/grasp_verify.onnx")


def test_servo_step_goes_forward_when_the_table_stops_it_going_down():
    """Pointing steeply down with the jaw tips at min_height_m and the cube still small, advancing along the line of
    sight would go down into the table; the step goes forward instead (it hovered over the cube on 2026-12-09)."""
    from yogurt import grasp, kinematics
    s = config.load("laptop").grasp.script
    joints = {"shoulder_pan": -4.9, "shoulder_lift": -15.9, "elbow_flex": 41.4, "wrist_flex": 46.0,
              "wrist_roll": -78.0, "gripper": 89.6}   # where it hovered on gurt: 24 cm out, 4 cm up, 72° down
    reach, height, pitch = kinematics.plane(joints)
    assert height < 0.045 and pitch > 65, (height, pitch)
    first = grasp.Look(0.45, 0.55, 0.12)
    start = grasp.Start(first, 0.09, 73.0)
    look = grasp.Look(0.47, 0.62, 0.20)   # where it should be at this size, but too small: advance
    pose, why = grasp.servo_step(joints, look, start, s, 1, 70.0)
    new_reach, new_height, _ = kinematics.plane({**joints, **pose})
    assert new_height >= s.min_height_m - 0.005, new_height
    assert new_reach > reach + 0.01, (reach, new_reach, why)



def test_scripted_cup_grasp_goes_straight_in_until_the_picture_is_white(monkeypatch):
    """From the start position the jaw tips move straight in (height and gripper angle stay) until the bottom right
    of the wrist picture is white; then the gripper closes and lifts. The base is turned 5° from where Check
    centred the cup, once, and stays there."""
    from yogurt import kinematics
    start = {"shoulder_lift": -5.4, "elbow_flex": 86.4, "wrist_flex": -72.7}
    reach0, height0, pitch0 = kinematics.plane(start)
    assert (round(reach0, 2), round(height0, 2), round(pitch0, 1)) == (0.27, 0.07, 8.3)

    async def scenario():
        brain = make_brain(monkeypatch)
        brain.cfg.grasp["mode"] = "scripted-cup"
        brain.cfg.grasp.cup.update(speed_mps=0.05, min_tip_m=0.0)
        read = brain.arm.bus.read_positions

        def sagging_servos():   # the real arm, stretched out, sags: 4 cm low and tipped down (12 cm in here, not 18)
            pos = read()
            sag = min(max((kinematics.plane(pos)[0] - reach0) / 0.12, 0.0), 1.5)
            return {**pos, "shoulder_lift": pos["shoulder_lift"] + 4 * sag, "elbow_flex": pos["elbow_flex"] + 2.5 * sag}

        brain.arm.bus.read_positions = sagging_servos
        moves, goto = [], brain.arm.goto

        async def recording_goto(pose, *args, **kwargs):
            if brain.state == "GRASP" and not any("is white" in e["message"] for e in brain.events):
                moves.append(dict(pose))
            await goto(pose, *args, **kwargs)

        brain.arm.goto = recording_goto
        assert "grasp" in brain.cfg.poses   # in Teach / test, with grasp.cup.start until it is taught
        seen = []   # (reach, height, pitch, shoulder_pan) of the arm at every picture while it moves in

        class Camera(TickingCamera):
            def read(self, max_age_s=1.0):
                reach, height, pitch = kinematics.plane(brain.arm.pos)
                said = [e["message"] for e in brain.events]
                lined_up, white_now = any("at the grasp pose" in m for m in said), any("is white" in m for m in said)
                if brain.state == "GRASP" and lined_up and not white_now:
                    seen.append((reach, height, pitch, brain.arm.pos["shoulder_pan"]))
                white = reach >= reach0 + 0.12 and brain.state == "GRASP"
                return np.full((360, 640, 3), 255 if white else 0, np.uint8)

        class Detector:
            def detect(self, frame, min_score):
                return [vision.Detection((280, 150, 360, 250), 0.9, "yogurt")]   # Check's cup, straight ahead

        brain.wrist, brain.detector = Camera(), Detector()
        runner = asyncio.ensure_future(brain.run())
        brain.go("IDLE")
        await reach(brain, "IDLE")
        brain.go("CHECK")
        await reach(brain, "GRASP")
        while brain.state == "GRASP":
            await asyncio.sleep(0.02)
        assert brain.state == "VERIFY", [e["message"] for e in brain.events][-4:]
        moving = [s for s in seen if s[0] > reach0 + 0.03]   # the simulated servos need a moment to catch up first
        assert moving and max(s[0] for s in moving) < reach0 + 0.18, "it did not stop soon after the picture went white"
        # The sag grows as it goes in and the correction needs a moment to catch up: near the line all along, on it
        # once settled (uncorrected, 12 cm in it is 2-3 cm low and 6° tipped down).
        assert all(abs(s[1] - height0) < 0.03 and abs(s[2] - pitch0) < 8.0 for s in moving), moving[:3]
        tail = moving[len(moving) * 2 // 3:]
        assert all(abs(s[1] - height0) < 0.012 and abs(s[2] - pitch0) < 2.5 for s in tail), tail[:3]
        assert all(abs(s[3] - (brain.request.yogurt_pan - 5)) < 0.7 for s in moving), "the base is not 5° left"
        assert any("is white" in e["message"] for e in brain.events)
        assert [set(m) for m in moves[:3]] == [{"shoulder_pan", "shoulder_lift", "gripper"},
                                                {"elbow_flex", "wrist_flex"}, {"shoulder_lift"}], moves[:4]
        assert moves[0]["shoulder_lift"] == pytest.approx(brain.arm.clamp({"shoulder_lift": -60.0})["shoulder_lift"])
        assert moves[2]["shoulder_lift"] == pytest.approx(start["shoulder_lift"])   # back first, forward last
        runner.cancel()

    asyncio.run(scenario())


def test_read_layout_by_word_rules():
    """The usual layout sentences are read without the language model, which got "then target" wrong."""
    for said, mentions in LAYOUT_EXAMPLES:
        assert read_layout(said).mentions == mentions, said
    assert read_layout("Milk on left, then coffee, then sugar, then target").mentions == [
        ("milk", "left"), ("coffee", "next"), ("sugar", "next"), ("target", "next")]
    assert read_layout("from the right: milk, coffee") is None   # left to the language model
    # said in any order, solved together: the sugar is the middle cup the others leave free
    for said in ("milk on the left then coffee, the target is on the right, and the sugar is in the middle",
                 "the sugar is in the middle, the target on the right, milk on the left then coffee"):
        assert read_layout(said).cups(4) == ["milk", "coffee", "sugar", "target"], said
