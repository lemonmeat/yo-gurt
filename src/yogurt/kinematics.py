"""SO-101 kinematics: where the gripper is for a set of joint angles, and the angles that put it somewhere else.

The chain is TheRobotStudio's so101_new_calib.urdf (SO-ARM100 repository, Apache-2.0), the model made for
LeRobot's calibration: 0° is the middle of each joint's calibrated range, as in the LeRobot degrees the arm uses.
Each joint turns about its own z axis. The gripper point is the URDF's gripper_frame, between the jaw tips.

shoulder_lift, elbow_flex and wrist_flex turn about parallel axes, so for a given pan the gripper moves in one
vertical plane, described by three numbers (plane()):
  reach   how far forward the gripper point is from the base, in metres
  height  how high it is above the base, in metres
  pitch   how far the gripper points below horizontal, in degrees: shoulder_lift + elbow_flex + wrist_flex
solve() finds the shoulder_lift, elbow_flex and wrist_flex for a reach, height and pitch; pan and wrist_roll
are left alone.
"""

import numpy as np

# (joint, origin xyz in metres, origin rpy in radians), base to gripper point, from so101_new_calib.urdf.
CHAIN = [
    ("shoulder_pan", (0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    ("elbow_flex", (-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    ("wrist_flex", (-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    ("wrist_roll", (5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    (None, (-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0)),  # fixed: wrist to the gripper point
]
ARM = ("shoulder_lift", "elbow_flex", "wrist_flex")


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _turn(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gripper(joints: dict[str, float]) -> np.ndarray:
    """Position of the gripper point (x forward, y left, z up, metres) in the base frame."""
    rotation, position = np.eye(3), np.zeros(3)
    for name, xyz, rpy in CHAIN:
        position = position + rotation @ np.array(xyz)
        rotation = rotation @ _rpy(*rpy)
        if name is not None:
            rotation = rotation @ _turn(joints.get(name, 0.0))
    return position


def plane(joints: dict[str, float]) -> tuple[float, float, float]:
    """(reach, height, pitch) of the gripper: where it is in the vertical plane its pan points along."""
    x, _, z = gripper({**joints, "shoulder_pan": 0.0})
    return float(x), float(z), float(sum(joints[j] for j in ARM))


def solve(joints: dict[str, float], reach: float, height: float, pitch: float) -> dict[str, float] | None:
    """shoulder_lift, elbow_flex and wrist_flex that put the gripper at (reach, height) pointing `pitch` degrees
    down, starting the search from `joints` so the arm keeps its elbow-up shape. None if it cannot get there."""
    lift, elbow = joints["shoulder_lift"], joints["elbow_flex"]

    def where(lift: float, elbow: float) -> np.ndarray:
        x, z, _ = plane({**joints, "shoulder_lift": lift, "elbow_flex": elbow, "wrist_flex": pitch - lift - elbow})
        return np.array([x, z])

    goal = np.array([reach, height])
    for _ in range(30):  # Newton steps on (lift, elbow); wrist_flex follows from the pitch
        miss = goal - where(lift, elbow)
        if np.hypot(*miss) < 1e-4:
            return {"shoulder_lift": lift, "elbow_flex": elbow, "wrist_flex": pitch - lift - elbow}
        here = where(lift, elbow)
        jacobian = np.column_stack([(where(lift + 0.1, elbow) - here) / 0.1, (where(lift, elbow + 0.1) - here) / 0.1])
        step = np.linalg.lstsq(jacobian, miss, rcond=None)[0]
        step *= min(1.0, 10.0 / max(np.abs(step).max(), 1e-9))  # at most 10° per step
        lift, elbow = lift + step[0], elbow + step[1]
    return None
