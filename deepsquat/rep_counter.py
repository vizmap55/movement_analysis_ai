from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from deepsquat.angles import Measurements
from deepsquat.config import RepCounterConfig


class Phase(StrEnum):
    STANDING = "standing"
    DESCENDING = "descending"
    ASCENDING = "ascending"


PHASE_LABELS = {
    Phase.STANDING: "서 있음",
    Phase.DESCENDING: "내려가는 중",
    Phase.ASCENDING: "올라오는 중",
}


@dataclass(frozen=True)
class Rep:
    index: int
    start_frame: int
    bottom_frame: int
    end_frame: int
    start_time: float
    end_time: float
    min_knee_angle: float
    bottom: Measurements
    min_knee_ankle_ratio: float | None


@dataclass(frozen=True)
class RepUpdate:
    phase: Phase
    completed: Rep | None = None
    new_bottom: bool = False
    discarded: bool = False
    set_ended: bool = False


class RepCounter:
    def __init__(self, config: RepCounterConfig) -> None:
        self._cfg = config
        self.phase = Phase.STANDING
        self.count = 0
        self._last_seen: float | None = None
        self._last_rep_end: float | None = None
        self._clear_rep()

    def _clear_rep(self) -> None:
        self._start_frame = 0
        self._start_time = 0.0
        self._min_angle = 0.0
        self._bottom_frame = 0
        self._bottom: Measurements | None = None
        self._min_ratio: float | None = None

    @property
    def in_squat(self) -> bool:
        return self.phase is not Phase.STANDING and self._min_angle <= self._cfg.min_rep_depth_angle

    def reset(self) -> None:
        self.phase = Phase.STANDING
        self.count = 0
        self._last_seen = None
        self._last_rep_end = None
        self._clear_rep()

    def update(self, frame_index: int, t: float, measurements: Measurements | None) -> RepUpdate:
        angle = measurements.knee_angle if measurements is not None else None
        if angle is None:
            discarded = self._handle_missing(t)
            return RepUpdate(self.phase, discarded=discarded, set_ended=self._check_set_end(t))
        self._last_seen = t
        if measurements.feet_moved and self.phase is not Phase.STANDING:
            self.phase = Phase.STANDING
            self._clear_rep()
            return RepUpdate(self.phase, discarded=True, set_ended=self._check_set_end(t))
        completed = None
        new_bottom = False
        discarded = False
        if self.phase is Phase.STANDING:
            if angle < self._cfg.descend_knee_angle:
                self.phase = Phase.DESCENDING
                self._start_frame = frame_index
                self._start_time = t
                self._set_bottom(frame_index, angle, measurements)
                self._min_ratio = measurements.knee_ankle_ratio
                new_bottom = True
        else:
            self._track_ratio(measurements.knee_ankle_ratio)
            if angle < self._min_angle:
                self._set_bottom(frame_index, angle, measurements)
                self.phase = Phase.DESCENDING
                new_bottom = True
            elif self.phase is Phase.DESCENDING and angle > self._min_angle + self._cfg.ascend_margin:
                self.phase = Phase.ASCENDING
            if angle > self._cfg.standing_knee_angle:
                if self._min_angle <= self._cfg.min_rep_depth_angle:
                    completed = self._finish(frame_index, t)
                else:
                    discarded = True
                self.phase = Phase.STANDING
                self._clear_rep()
        return RepUpdate(self.phase, completed, new_bottom, discarded, self._check_set_end(t))

    def _set_bottom(self, frame_index: int, angle: float, measurements: Measurements) -> None:
        self._min_angle = angle
        self._bottom_frame = frame_index
        self._bottom = measurements

    def _track_ratio(self, ratio: float | None) -> None:
        if ratio is None:
            return
        if self._min_ratio is None or ratio < self._min_ratio:
            self._min_ratio = ratio

    def _finish(self, frame_index: int, t: float) -> Rep:
        self.count += 1
        self._last_rep_end = t
        return Rep(
            index=self.count,
            start_frame=self._start_frame,
            bottom_frame=self._bottom_frame,
            end_frame=frame_index,
            start_time=self._start_time,
            end_time=t,
            min_knee_angle=self._min_angle,
            bottom=self._bottom,
            min_knee_ankle_ratio=self._min_ratio,
        )

    def _handle_missing(self, t: float) -> bool:
        if self.phase is Phase.STANDING or self._last_seen is None:
            return False
        if t - self._last_seen < self._cfg.lost_person_reset_sec:
            return False
        self.phase = Phase.STANDING
        self._clear_rep()
        return True

    def _check_set_end(self, t: float) -> bool:
        if self.count == 0 or self.phase is not Phase.STANDING or self._last_rep_end is None:
            return False
        if t - self._last_rep_end < self._cfg.set_end_idle_sec:
            return False
        self.count = 0
        self._last_rep_end = None
        return True

    def end_set(self) -> None:
        self.count = 0
        self._last_rep_end = None
        self.phase = Phase.STANDING
        self._clear_rep()
