"""The arm. Every motion command in the project goes through Arm, which keeps the servos safe:

- targets are clamped to the calibrated joint range (minus a margin),
- the commanded position moves at a bounded speed, never in one jump,
- the command never runs more than a few degrees ahead of where the arm really is, so a blocked
  arm is not pushed harder and harder,
- servo temperature is watched, and torque is released if one overheats.

While a cup is held, two locks keep it upright (lock_roll, lock_pitch): wrist_roll stays at one angle, and
wrist_flex follows shoulder_lift and elbow_flex so that the gripper's pitch (their sum, see kinematics.py) never
changes, at every tick and not only at the end of a move. Carrying, the body moves in a straight line in joint
space (every joint arrives together, so the pitch stays inside its start and end values) at arm.carry_speed_dps,
speeding up and slowing down at arm.carry_accel_dps2 so the cup's contents do not slosh.

hold() is Safe Stop (freeze, servos stay powered); kill() is Kill (servos released, port closed).
"""

import asyncio
import glob
import json
import logging
import os
import threading
import time
from bisect import bisect_left
from collections import deque
from pathlib import Path

from . import config

log = logging.getLogger("yogurt.arm")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
BODY = JOINTS[:5]
PITCH = ("shoulder_lift", "elbow_flex", "wrist_flex")   # their sum is the gripper's pitch (kinematics.plane)
ENCODER_MAX = 4095  # STS3215 ticks per turn - 1, as LeRobot uses for its degree conversion


class ArmError(RuntimeError):
    pass


def joint_limits(calibration: dict, margin_deg: float) -> dict[str, tuple[float, float]]:
    """Usable range per joint. LeRobot degrees are measured from the middle of the calibrated range."""
    limits = {}
    for joint in BODY:
        half = (calibration[joint]["range_max"] - calibration[joint]["range_min"]) / 2 * 360 / ENCODER_MAX
        limits[joint] = (-half + margin_deg, half - margin_deg)
    limits["gripper"] = (0.0, 100.0)
    return limits


def find_port(exclude: str | None = None) -> str:
    patterns = ["/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"]
    # Resolve symlinks so a stable /dev/serial/by-id/... leader path still excludes its /dev/ttyACM* node.
    skip = os.path.realpath(exclude) if exclude else None
    ports = sorted(p for p in {p for pattern in patterns for p in glob.glob(pattern)} if os.path.realpath(p) != skip)
    if len(ports) == 1:
        return ports[0]
    if not ports:
        raise ArmError("no USB serial adapter found - is the arm plugged in and powered?")
    raise ArmError(f"several serial ports found ({', '.join(ports)}) - set the port in the hardware config")


def open_feetech(kind: str, port: str, calibration_file: Path):
    """Open a LeRobot SO-101 follower or leader without its interactive calibration prompt."""
    try:  # LeRobot >= 0.6
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    except ImportError:  # older LeRobot, as in the project's Movement_mvp.py
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

    if not calibration_file.exists():
        raise ArmError(f"calibration file {calibration_file} not found")
    make, make_cfg = (SO101Follower, SO101FollowerConfig) if kind == "follower" else (SO101Leader, SO101LeaderConfig)
    device = make(make_cfg(port=port, id=calibration_file.stem, calibration_dir=calibration_file.parent,
                           use_degrees=True))
    bus = device.bus
    bus.connect()
    try:
        bus.disable_torque()
        if not bus.is_calibrated:
            log.warning("%s: servo memory differs from %s - writing the file's calibration to the servos",
                        kind, calibration_file.name)
            bus.write_calibration(device.calibration)
        if kind == "follower":
            # configure() ends by switching torque on; make sure that cannot move anything.
            bus.sync_write("Goal_Position", bus.sync_read("Present_Position", num_retry=3))
        device.configure()
    except Exception:
        bus.disconnect(disable_torque=True)
        raise
    return device


class ServoBus:
    """The real follower arm."""

    def __init__(self, port: str, calibration_file: Path):
        # Keep the follower object itself: LeRobot disconnects the bus when that object is garbage-collected.
        self.follower = open_feetech("follower", port, calibration_file)
        self.bus = self.follower.bus

    def read_positions(self) -> dict[str, float]:
        return self.bus.sync_read("Present_Position", num_retry=3)

    def write_goals(self, goals: dict[str, float]) -> None:
        self.bus.sync_write("Goal_Position", goals)

    def set_torque(self, on: bool) -> None:
        if on:
            self.bus.sync_write("Goal_Position", self.read_positions())
            self.bus.enable_torque(num_retry=3)
        else:
            self.bus.disable_torque(num_retry=3)

    def read_health(self) -> dict[str, dict]:
        temps = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=3)
        loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=3)
        return {j: {"temp_c": int(temps[j]), "load_pct": loads[j] / 10} for j in JOINTS}

    def close(self) -> None:
        self.bus.disconnect(disable_torque=True)


class SimBus:
    """Stands in for the servos when arm.port is 'sim': joints glide toward their goals."""

    def __init__(self, start: dict[str, float]):
        self.pos, self.goal, self.torque, self.t = dict(start), dict(start), False, time.monotonic()

    def read_positions(self) -> dict[str, float]:
        now = time.monotonic()
        blend = min(1.0, (now - self.t) * 15)
        self.t = now
        if self.torque:
            for joint in JOINTS:
                self.pos[joint] += (self.goal[joint] - self.pos[joint]) * blend
        return dict(self.pos)

    def write_goals(self, goals: dict[str, float]) -> None:
        self.goal.update(goals)

    def set_torque(self, on: bool) -> None:
        self.goal, self.torque = dict(self.pos), on

    def read_health(self) -> dict[str, dict]:
        return {j: {"temp_c": 30, "load_pct": 0.0} for j in JOINTS}

    def close(self) -> None:
        self.torque = False


class Arm:
    def __init__(self, cfg):
        self.cfg, self.settings = cfg, cfg.arm
        self.calibration_file = config.path(cfg.arm.calibration)
        self.limits = joint_limits(json.loads(self.calibration_file.read_text()), cfg.arm.limit_margin_deg)
        self.sim = cfg.arm.port == "sim"
        self.bus = None
        self.connected = False
        self.torque = False
        self.fault: str | None = None      # why the arm is down, shown in the UI
        self.pos = dict.fromkeys(JOINTS, 0.0)       # measured
        self.cmd = dict(self.pos)                    # what the servos are being told right now
        self.target = dict(self.pos)                 # where cmd is heading
        self.pan_log: deque = deque(maxlen=900)      # (time, measured shoulder_pan): the last ~30 s
        self.speed = cfg.arm.speed_dps
        self.roll_lock: float | None = None    # wrist_roll held here (lock_roll)
        self.pitch_lock: float | None = None   # shoulder_lift + elbow_flex + wrist_flex held here (lock_pitch)
        self._path_speed = 0.0                 # deg/s of the leading joint while carrying or gliding (the ramp)
        self.glide = False                     # a goto() without a cup is under way: one smooth, ramped path (_step)
        self.health: dict[str, dict] = {}
        self.port: str | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False

    # ---- connection -------------------------------------------------------------------------

    def connect(self) -> None:
        """Open the bus and hold the arm exactly where it is."""
        self.kill("reconnecting")
        try:
            if self.sim:
                self.port, self.bus = "sim", SimBus(self.clamp(self.cfg.poses.idle))
            else:
                port = self.cfg.arm.port
                self.port = find_port(exclude=self.cfg.leader.port) if port == "auto" else port
                self.bus = ServoBus(self.port, self.calibration_file)
            with self._lock:
                self.bus.set_torque(True)
                self.pos = self.bus.read_positions()
                self.cmd, self.target = dict(self.pos), dict(self.pos)
                self.torque, self.connected, self.fault = True, True, None
                self.roll_lock = self.pitch_lock = None
        except Exception as e:
            self.kill(f"could not connect to the arm: {e}".strip())
            raise ArmError(self.fault) from e
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="arm", daemon=True)
        self._thread.start()
        log.info("arm connected on %s", self.port)

    def kill(self, reason: str = "kill switch") -> None:
        """Release every servo and close the port."""
        self._running = False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        with self._lock:
            if self.bus is not None:
                try:
                    self.bus.close()
                except Exception as e:  # the port may already be gone
                    log.warning("closing the arm: %s", e)
                self.bus = None
                log.info("arm released (%s)", reason)
            self.connected = self.torque = False
            self.fault = reason

    # ---- commands ---------------------------------------------------------------------------

    def clamp(self, pose: dict[str, float]) -> dict[str, float]:
        return {j: min(max(float(v), self.limits[j][0]), self.limits[j][1]) for j, v in pose.items()}

    # ---- locks: keep a held cup upright ------------------------------------------------------

    @property
    def carrying(self) -> bool:
        return self.roll_lock is not None or self.pitch_lock is not None

    def lock_roll(self, value: float | None) -> None:
        """Keep wrist_roll at value (None: free). Whatever else asks for wrist_roll, a policy included, is ignored."""
        with self._lock:
            self.roll_lock = None if value is None else self.clamp({"wrist_roll": value})["wrist_roll"]
            if self.roll_lock is not None:
                self.target["wrist_roll"] = self.roll_lock

    def lock_pitch(self, pitch: float | None) -> None:
        """Keep shoulder_lift + elbow_flex + wrist_flex at pitch (None: free): wrist_flex follows the other two.
        Locked at another pitch than now, wrist_flex glides there (at most twice arm.carry_speed_dps)."""
        with self._lock:
            before, self.pitch_lock = self.pitch_lock, pitch
            if pitch is not None:
                try:
                    self.target = {**self.target, **self._locked(self.target)}
                except ArmError:
                    self.pitch_lock = before
                    raise

    def pitch(self) -> float:
        """Where the gripper points now (commanded), in degrees below horizontal."""
        return sum(self.cmd[j] for j in PITCH)

    def _locked(self, pose: dict[str, float]) -> dict[str, float]:
        """pose with the locks applied: the locked roll, and the wrist_flex that keeps the locked pitch for the
        pose's shoulder_lift and elbow_flex (the current target's where the pose leaves them out). Raises ArmError if
        that wrist_flex is outside its range: tipping the cup is never the way to get somewhere."""
        pose = self.clamp(pose)
        if self.roll_lock is not None and "wrist_roll" in pose:
            pose["wrist_roll"] = self.roll_lock
        if self.pitch_lock is not None and any(j in pose for j in PITCH):
            lift = pose.get("shoulder_lift", self.target["shoulder_lift"])
            elbow = pose.get("elbow_flex", self.target["elbow_flex"])
            flex = self.pitch_lock - lift - elbow
            low, high = self.limits["wrist_flex"]
            if not low <= flex <= high:
                raise ArmError(f"cannot keep the cup level there: wrist_flex would have to be {flex:.0f}° "
                               f"(its range is {low:.0f}..{high:.0f}°) to hold the pitch at {self.pitch_lock:.0f}°")
            pose.update(shoulder_lift=lift, elbow_flex=elbow, wrist_flex=flex)
        return self.clamp(pose)

    def set_target(self, pose: dict[str, float], speed: float | None = None) -> None:
        """Head for pose (any subset of joints) at speed deg/s. Returns immediately. With a lock on, the locked
        joints are worked out here (_locked), and a pose the cup cannot be kept level in raises ArmError. Streamed
        targets (a policy's actions, teleoperation) never glide: only goto() asks for that."""
        with self._lock:
            self.glide = False
            self.target.update(self._locked(pose))
            self.speed = min(speed or self.settings.speed_dps, self.settings.max_speed_dps)

    async def goto(self, pose: dict[str, float], speed: float | None = None,
                   close_enough_deg: float | None = None, glide: bool | None = None) -> None:
        """Move to pose and wait until the arm is there. Raises ArmError if it cannot get there.

        glide: without a cup the joints move as one smooth path (leading joint at `speed`, ramping up and down at
        arm.glide_accel_dps2), not each at full speed from the first instant and stopping dead; holding a cup that is
        always so, gentler (carry_speed_dps, carry_accel_dps2). Default: glide when no cup is held.

        close_enough_deg: half a second after the command has arrived, every joint this near is good enough (a
        stretched-out arm sags a few degrees short of a lift, and would otherwise stand still until the deadline).
        Holding a cup (a roll or pitch lock) it is arm.carry_tolerance_deg unless given: the shoulder sags 5-6° under
        the cup's weight, and Safe Stop on "did not reach its target" at every lift of it."""
        if not (self.connected and self.torque):
            raise ArmError(self.fault or "arm servos are released")
        if close_enough_deg is None and self.carrying:
            close_enough_deg = self.settings.carry_tolerance_deg
        self.set_target(pose, speed)
        self.glide = not self.carrying if glide is None else glide
        try:
            await self._wait_for(pose, close_enough_deg)
        finally:
            self.glide = False

    async def _wait_for(self, pose: dict[str, float], close_enough_deg: float | None) -> None:
        """The waiting half of goto()."""
        with self._lock:
            goal = self._locked(pose)
        travel = max((abs(goal[j] - self.pos[j]) for j in goal), default=0.0)
        deadline = time.monotonic() + travel / self.speed * 2 + 4
        arrived = None   # when the command reached the goal
        while True:
            await asyncio.sleep(0.05)
            if not (self.connected and self.torque):
                raise ArmError(self.fault or "arm servos were released during a move")
            if any(self.target[j] != goal[j] for j in goal):
                raise ArmError("move interrupted by another command")
            body = [j for j in goal if j != "gripper"]
            if all(self.cmd[j] == goal[j] for j in goal):
                arrived = arrived or time.monotonic()
                off = max((abs(self.pos[j] - goal[j]) for j in body), default=0.0)
                if off < self.settings.tolerance_deg:
                    return
                if close_enough_deg is not None and off < close_enough_deg and time.monotonic() - arrived > 0.5:
                    return
            if time.monotonic() > deadline:
                self.hold()
                off = {j: round(self.pos[j] - goal[j], 1) for j in body}
                raise ArmError(f"arm did not reach its target (blocked?) - error per joint {off}")

    def hold(self) -> None:
        """Safe Stop: freeze the commanded position, so the servos stop and keep holding there."""
        with self._lock:
            self.target = dict(self.cmd)

    def set_torque(self, on: bool) -> None:
        """Release (False) or re-engage (True) the servos while staying connected, for teaching poses."""
        with self._lock:
            if self.bus is None:
                raise ArmError(self.fault or "arm is not connected")
            self.bus.set_torque(on)
            self.pos = self.bus.read_positions()
            self.cmd, self.target, self.torque = dict(self.pos), dict(self.pos), on

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "connected": self.connected, "torque": self.torque, "sim": self.sim, "port": self.port,
                "fault": self.fault, "limits": self.limits, "health": self.health,
                "pos": {j: round(v, 1) for j, v in self.pos.items()},
                "target": {j: round(v, 1) for j, v in self.target.items()},
                "locks": {"roll": self.roll_lock, "pitch": self.pitch_lock,
                          "pitch_now": round(sum(self.pos[j] for j in PITCH), 1)},
            }

    def pan_at(self, t: float) -> float:
        """Where shoulder_pan was at a past time.monotonic() moment (the reading closest to it). The base
        camera and its microphones turn with this joint, so this says where they were facing."""
        with self._lock:
            if not self.pan_log:
                return self.pos["shoulder_pan"]
            i = bisect_left(self.pan_log, t, key=lambda entry: entry[0])
            near = [self.pan_log[j] for j in (i - 1, i) if 0 <= j < len(self.pan_log)]
            return min(near, key=lambda entry: abs(entry[0] - t))[1]

    # ---- control loop -----------------------------------------------------------------------

    def _step(self, dt: float) -> None:
        """Advance the commanded position one tick toward the target, inside every safety bound."""
        carrying, flex_before = self.carrying, self.cmd["wrist_flex"]
        smooth = carrying or self.glide
        if smooth:
            # One straight line in joint space for the whole body, the leading joint at a speed that ramps up and
            # down (never faster than it can still stop by the target), so every joint arrives at the same moment.
            deltas = {j: self.target[j] - self.cmd[j] for j in BODY}
            left = max(abs(d) for d in deltas.values())
            if carrying:
                speed, accel = min(self.speed, self.settings.carry_speed_dps), self.settings.carry_accel_dps2
            else:
                speed, accel = self.speed, self.settings.glide_accel_dps2
            self._path_speed = min(speed, self._path_speed + accel * dt, (2 * accel * left) ** 0.5)
            share = min(1.0, self._path_speed * dt / left) if left > 1e-6 else 1.0
        else:
            self._path_speed = 0.0
        for joint in JOINTS:
            delta = self.target[joint] - self.cmd[joint]
            if smooth and joint != "gripper":
                cmd = self.cmd[joint] + delta * share
            else:
                max_step = (self.settings.gripper_speed if joint == "gripper" else self.speed) * dt
                cmd = self.cmd[joint] + min(max(delta, -max_step), max_step)
            if joint != "gripper":  # the gripper is allowed to squeeze; LeRobot caps its torque
                lead = self.settings.max_lead_deg
                cmd = min(max(cmd, self.pos[joint] - lead), self.pos[joint] + lead)
            # Inside the soft range always; a joint that starts outside it (resting on an end stop)
            # may stay where it is or come inwards, never go further out.
            low, high = self.limits[joint]
            self.cmd[joint] = min(max(cmd, min(low, self.cmd[joint])), max(high, self.cmd[joint]))
        if self.pitch_lock is not None:
            # Every tick: the pitch is what keeps the cup upright. Twice the carrying speed always keeps up with
            # shoulder and elbow moving together; a new pitch (re-levelling) is reached at that speed, not in a jump.
            low, high = self.limits["wrist_flex"]
            want = self.pitch_lock - self.cmd["shoulder_lift"] - self.cmd["elbow_flex"]
            most = 2 * self.settings.carry_speed_dps * dt
            flex = flex_before + min(max(want - flex_before, -most), most)
            lead = self.settings.max_lead_deg
            flex = min(max(flex, self.pos["wrist_flex"] - lead), self.pos["wrist_flex"] + lead)
            self.cmd["wrist_flex"] = min(max(flex, low), high)

    def _loop(self) -> None:
        period = 1.0 / self.settings.rate_hz
        failures, next_health = 0, 0.0
        hot_reads = dict.fromkeys(JOINTS, 0)   # consecutive health reads at or over max_temp_c, per joint
        while self._running:
            started = time.monotonic()
            try:
                with self._lock:
                    self.pos = self.bus.read_positions()
                    self.pan_log.append((started, self.pos["shoulder_pan"]))
                    if self.torque:
                        self._step(period)
                        self.bus.write_goals(self.cmd)
                    if started >= next_health:
                        self.health = self.bus.read_health()
                        next_health = started + 1.0
                        for j, h in self.health.items():
                            hot_reads[j] = hot_reads[j] + 1 if h["temp_c"] >= self.settings.max_temp_c else 0
                            if hot_reads[j] == 1:
                                log.warning("%s reads %s°C; releasing the arm if it still does after %d reads",
                                            j, h["temp_c"], self.settings.max_temp_reads)
                failures = 0
            except Exception as e:
                failures += 1
                log.warning("arm bus error (%d in a row): %s", failures, e)
                if failures >= 10:
                    threading.Thread(target=self.kill, args=(f"lost contact with the arm: {e}",)).start()
                    return
            # A servo can misreport its temperature for a moment (e.g. 32 -> 150 °C as a move starts) while a
            # real overheat builds over minutes, so only a reading that stays hot for max_temp_reads counts.
            hot = [f"{j} {self.health[j]['temp_c']}°C" for j, n in hot_reads.items() if n >= self.settings.max_temp_reads]
            if hot:
                threading.Thread(target=self.kill, args=(f"servo overheating: {', '.join(hot)}",)).start()
                return
            time.sleep(max(0.0, period - (time.monotonic() - started)))
