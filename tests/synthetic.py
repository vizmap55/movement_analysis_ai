import math

import numpy as np

from deepsquat.keypoints import LEGS, NUM_KEYPOINTS, Kp

SHIN = 150.0
THIGH = 150.0
TORSO = 200.0
MAX_SHIN_TILT = 35.0
VISIBLE = 0.9
HIDDEN = 0.1


def _tilts(knee_angle: float) -> tuple[float, float]:
    shin = min((180.0 - knee_angle) / 2.0, MAX_SHIN_TILT)
    return shin, 180.0 - knee_angle - shin


def side_pose(knee_angle: float, torso_lean: float = 10.0, leg: str = "left") -> tuple[np.ndarray, np.ndarray]:
    shin_tilt, thigh_tilt = (math.radians(v) for v in _tilts(knee_angle))
    lean = math.radians(torso_lean)
    ankle = np.array([400.0, 600.0])
    knee = ankle + SHIN * np.array([math.sin(shin_tilt), -math.cos(shin_tilt)])
    hip = knee + THIGH * np.array([-math.sin(thigh_tilt), -math.cos(thigh_tilt)])
    shoulder = hip + TORSO * np.array([math.sin(lean), -math.cos(lean)])
    points = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    scores = np.full(NUM_KEYPOINTS, HIDDEN, dtype=np.float32)
    for side in LEGS.values():
        for joint, position in zip(side.joints, (shoulder, hip, knee, ankle), strict=True):
            points[joint] = position
    for joint in LEGS[leg].joints:
        scores[joint] = VISIBLE
    head = shoulder + np.array([15.0, -45.0])
    for joint in (Kp.NOSE, Kp.L_EYE, Kp.R_EYE, Kp.L_EAR, Kp.R_EAR):
        points[joint] = head
        scores[joint] = VISIBLE
    for joint in (Kp.L_ELBOW, Kp.R_ELBOW, Kp.L_WRIST, Kp.R_WRIST):
        points[joint] = shoulder + np.array([40.0, 30.0])
        scores[joint] = VISIBLE
    return points, scores


def front_pose(knee_angle: float, knee_ratio: float = 1.1) -> tuple[np.ndarray, np.ndarray]:
    shin_tilt, thigh_tilt = (math.radians(v) for v in _tilts(knee_angle))
    ankle_y = 600.0
    knee_y = ankle_y - SHIN * math.cos(shin_tilt)
    hip_y = knee_y - THIGH * math.cos(thigh_tilt)
    shoulder_y = hip_y - TORSO
    center = 400.0
    half = {"ankle": 80.0, "knee": 80.0 * knee_ratio, "hip": 55.0, "shoulder": 70.0}
    ys = {"ankle": ankle_y, "knee": knee_y, "hip": hip_y, "shoulder": shoulder_y}
    points = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    scores = np.full(NUM_KEYPOINTS, VISIBLE, dtype=np.float32)
    for name, sign in (("left", 1.0), ("right", -1.0)):
        leg = LEGS[name]
        for joint, part in zip(leg.joints, ("shoulder", "hip", "knee", "ankle"), strict=True):
            points[joint] = (center + sign * half[part], ys[part])
    for joint in (Kp.NOSE, Kp.L_EYE, Kp.R_EYE, Kp.L_EAR, Kp.R_EAR):
        points[joint] = (center, shoulder_y - 50.0)
    for joint, sign in ((Kp.L_ELBOW, 1.0), (Kp.L_WRIST, 1.0), (Kp.R_ELBOW, -1.0), (Kp.R_WRIST, -1.0)):
        points[joint] = (center + sign * 90.0, shoulder_y + 80.0)
    return points, scores


def scale_pose(pose: tuple[np.ndarray, np.ndarray], scale: float) -> tuple[np.ndarray, np.ndarray]:
    points, scores = pose
    center = np.array([400.0, 360.0], dtype=np.float32)
    return (center + (points - center) * scale).astype(np.float32), scores.copy()


def squat_angles(bottom: float, standing: int = 8, steps: int = 12, hold: int = 6) -> list[float]:
    down = list(np.linspace(178.0, bottom, steps))
    up = list(np.linspace(bottom, 178.0, steps))
    return [178.0] * standing + down + [bottom] * hold + up[1:] + [178.0] * standing


class FakePoseModel:
    def __init__(self, poses: list[tuple[np.ndarray, np.ndarray]], boxes: np.ndarray | None = None) -> None:
        self.poses = list(poses)
        self.boxes = boxes if boxes is not None else np.array([[100.0, 50.0, 700.0, 680.0]], dtype=np.float32)
        self.detect_calls = 0
        self.estimate_calls = 0

    def detect_people(self, rgb: np.ndarray) -> np.ndarray:
        self.detect_calls += 1
        return self.boxes

    def estimate(self, rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = min(self.estimate_calls, len(self.poses) - 1)
        self.estimate_calls += 1
        points, scores = self.poses[index]
        return points.copy(), scores.copy()
