from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from deepsquat.config import SmoothingConfig
from deepsquat.keypoints import LEGS, Kp

STRAIGHT_ANGLE = 180.0


@dataclass(frozen=True)
class Measurements:
    knee_angle: float | None
    hip_angle: float | None
    torso_lean: float | None
    hip_below_knee: float | None
    knee_ankle_ratio: float | None
    leg: str | None
    feet_moved: bool = False


EMPTY_MEASUREMENTS = Measurements(None, None, None, None, None, None)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    norm = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm == 0.0:
        return None
    cosine = float(np.dot(ba, bc)) / norm
    return math.degrees(math.acos(_clamp(cosine, -1.0, 1.0)))


def tilt_from_vertical(bottom: np.ndarray, top: np.ndarray) -> float | None:
    vector = np.asarray(top, dtype=float) - np.asarray(bottom, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return None
    cosine = -vector[1] / norm
    return math.degrees(math.acos(_clamp(cosine, -1.0, 1.0)))


def foreshortening_angle(projected: float, reference: float) -> float | None:
    if reference <= 0.0:
        return None
    return math.degrees(math.acos(_clamp(projected / reference, 0.0, 1.0)))


def hip_below_knee_ratio(hip: np.ndarray, knee: np.ndarray) -> float | None:
    thigh = float(np.linalg.norm(np.asarray(hip, dtype=float) - np.asarray(knee, dtype=float)))
    if thigh == 0.0:
        return None
    return float(hip[1] - knee[1]) / thigh


def horizontal_gap_ratio(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> float | None:
    base = abs(float(b1[0]) - float(b2[0]))
    if base == 0.0:
        return None
    return abs(float(a1[0]) - float(a2[0])) / base


class KeypointSmoother:
    def __init__(self, alpha: float, min_score: float) -> None:
        self._alpha = alpha
        self._min_score = min_score
        self._points: np.ndarray | None = None
        self._valid: np.ndarray | None = None

    def reset(self) -> None:
        self._points = None
        self._valid = None

    def update(self, points: np.ndarray, scores: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        valid = np.asarray(scores) >= self._min_score
        if self._points is None or self._valid is None:
            self._points = points.copy()
            self._valid = valid
            return self._points.copy()
        blend = valid & self._valid
        snap = valid & ~self._valid
        self._points[blend] = self._alpha * points[blend] + (1.0 - self._alpha) * self._points[blend]
        self._points[snap] = points[snap]
        self._valid = valid
        return self._points.copy()


class MeasurementExtractor:
    def __init__(self, view: str, min_score: float, smoothing: SmoothingConfig) -> None:
        self.view = view
        self._min_score = min_score
        self._switch_margin = smoothing.side_switch_margin
        self._decay = smoothing.front_reference_decay_per_sec
        self._foot_move_ratio = smoothing.front_foot_move_ratio
        self._settle_sec = smoothing.front_settle_sec
        self._leg: str | None = None
        self._references: dict[str, float] = {}
        self._anchors: dict[str, np.ndarray] = {}
        self._settle_until: float | None = None
        self._last_t: float | None = None

    def reset(self) -> None:
        self._leg = None
        self._references = {}
        self._anchors = {}
        self._settle_until = None
        self._last_t = None

    def measure(self, points: np.ndarray, scores: np.ndarray, t: float) -> Measurements:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if self.view == "side":
            return self._measure_side(points, scores)
        return self._measure_front(points, scores, t, dt)

    def _visible(self, scores: np.ndarray, *joints: int) -> bool:
        return all(scores[j] >= self._min_score for j in joints)

    def _choose_leg(self, scores: np.ndarray) -> str:
        quality = {name: float(np.mean(scores[list(leg.joints)])) for name, leg in LEGS.items()}
        best = max(quality, key=quality.get)
        if self._leg is None or quality[best] > quality[self._leg] + self._switch_margin:
            self._leg = best
        return self._leg

    def _measure_side(self, points: np.ndarray, scores: np.ndarray) -> Measurements:
        name = self._choose_leg(scores)
        leg = LEGS[name]
        shoulder, hip, knee, ankle = (points[j] for j in leg.joints)
        knee_angle = angle_at(hip, knee, ankle) if self._visible(scores, leg.hip, leg.knee, leg.ankle) else None
        has_torso = self._visible(scores, leg.shoulder, leg.hip)
        has_thigh = self._visible(scores, leg.hip, leg.knee)
        hip_angle = angle_at(shoulder, hip, knee) if has_torso and has_thigh else None
        torso_lean = tilt_from_vertical(hip, shoulder) if has_torso else None
        hip_below = hip_below_knee_ratio(hip, knee) if has_thigh else None
        return Measurements(knee_angle, hip_angle, torso_lean, hip_below, None, name)

    def _reference(self, key: str, value: float, dt: float, settling: bool) -> float:
        previous = self._references.get(key)
        reference = value
        if previous is not None and not settling:
            reference = max(previous * max(0.0, 1.0 - self._decay * dt), value)
        self._references[key] = reference
        return reference

    def _ankle_moved(self, name: str, ankle: np.ndarray) -> bool:
        anchor = self._anchors.get(name)
        shin = self._references.get(f"{name}_shin")
        if anchor is None or shin is None:
            return False
        return float(np.linalg.norm(ankle - anchor)) > self._foot_move_ratio * shin

    def _track_feet(self, points: np.ndarray, legs: list[str], t: float) -> bool:
        moved = any(self._ankle_moved(name, points[LEGS[name].ankle]) for name in legs)
        if moved:
            self._settle_until = t + self._settle_sec
        settled = self._settle_until is not None and t >= self._settle_until
        if settled:
            self._settle_until = None
        for name in legs:
            if moved or settled or name not in self._anchors:
                self._anchors[name] = points[LEGS[name].ankle].astype(float).copy()
        return moved

    def _measure_front(self, points: np.ndarray, scores: np.ndarray, t: float, dt: float) -> Measurements:
        ratio = None
        if self._visible(scores, Kp.L_KNEE, Kp.R_KNEE, Kp.L_ANKLE, Kp.R_ANKLE):
            ratio = horizontal_gap_ratio(points[Kp.L_KNEE], points[Kp.R_KNEE], points[Kp.L_ANKLE], points[Kp.R_ANKLE])
        legs = [name for name, leg in LEGS.items() if self._visible(scores, leg.hip, leg.knee, leg.ankle)]
        moved = self._track_feet(points, legs, t)
        settling = self._settle_until is not None
        estimates = []
        for name in legs:
            leg = LEGS[name]
            thigh = float(points[leg.knee][1] - points[leg.hip][1])
            shin = float(points[leg.ankle][1] - points[leg.knee][1])
            thigh_tilt = foreshortening_angle(thigh, self._reference(f"{name}_thigh", thigh, dt, settling))
            shin_tilt = foreshortening_angle(shin, self._reference(f"{name}_shin", shin, dt, settling))
            if thigh_tilt is not None and shin_tilt is not None:
                estimates.append(STRAIGHT_ANGLE - thigh_tilt - shin_tilt)
        knee_angle = float(np.mean(estimates)) if estimates else None
        return Measurements(knee_angle, None, None, None, ratio, None, moved)
