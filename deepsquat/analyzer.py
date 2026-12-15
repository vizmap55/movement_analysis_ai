from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import cv2
import numpy as np

from deepsquat.angles import KeypointSmoother, MeasurementExtractor, Measurements
from deepsquat.config import Config, validate_view
from deepsquat.drawing import draw_pose, encode_jpeg, resize_to_width
from deepsquat.keypoints import Segment
from deepsquat.pose import PersonTracker, PoseModel, PoseResult
from deepsquat.rep_counter import Phase, Rep, RepCounter
from deepsquat.rules import FAIL, PASS, UNKNOWN, CheckResult, evaluate_rep, live_issues, segments_for


@dataclass
class RepReport:
    rep: Rep
    checks: list[CheckResult]
    keyframe_jpeg: bytes | None

    @property
    def verdict(self) -> str:
        if any(check.failed for check in self.checks):
            return FAIL
        if self.checks and all(check.passed for check in self.checks):
            return PASS
        return UNKNOWN

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    @property
    def failed(self) -> list[CheckResult]:
        return [check for check in self.checks if check.failed]


@dataclass
class SetReport:
    set_id: str
    view: str
    started_at: datetime
    ended_at: datetime
    reps: list[RepReport]

    @property
    def pass_count(self) -> int:
        return sum(1 for rep in self.reps if rep.verdict == PASS)

    @property
    def unknown_count(self) -> int:
        return sum(1 for rep in self.reps if rep.verdict == UNKNOWN)


@dataclass
class FrameResult:
    frame_index: int
    width: int
    height: int
    pose: PoseResult | None
    points: np.ndarray | None
    scores: np.ndarray | None
    measurements: Measurements | None
    phase: Phase
    rep_count: int
    live: list[str]
    highlight: list[Segment]
    rep: RepReport | None = None
    set_report: SetReport | None = None
    discarded: bool = False


@dataclass
class _Bottom:
    frame: np.ndarray
    points: np.ndarray
    scores: np.ndarray


@dataclass
class _Highlight:
    segments: list[Segment] = field(default_factory=list)
    until: float = 0.0


class SquatAnalyzer:
    def __init__(self, config: Config, model: PoseModel, view: str | None = None) -> None:
        self._cfg = config
        self.view = view or config.capture.view
        validate_view(self.view)
        self._min_score = config.models.keypoint_min_score
        self._tracker = PersonTracker(model, config.models)
        self._smoother = KeypointSmoother(config.smoothing.ema_alpha, self._min_score)
        self._extractor = MeasurementExtractor(self.view, self._min_score, config.smoothing)
        self._counter = RepCounter(config.rep_counter)
        self._frame_index = 0
        self._bottom: _Bottom | None = None
        self._highlight = _Highlight()
        self._reps: list[RepReport] = []
        self._set_started: datetime | None = None

    @property
    def rep_count(self) -> int:
        return len(self._reps)

    def reset(self) -> None:
        self._tracker.reset()
        self._smoother.reset()
        self._extractor.reset()
        self._counter.reset()
        self._bottom = None
        self._highlight = _Highlight()
        self._reps = []
        self._set_started = None

    def set_view(self, view: str) -> SetReport | None:
        validate_view(view)
        report = self.end_set()
        self.view = view
        self._extractor = MeasurementExtractor(view, self._min_score, self._cfg.smoothing)
        self.reset()
        return report

    def end_set(self) -> SetReport | None:
        self._counter.end_set()
        if not self._reps:
            return None
        report = SetReport(
            set_id=self._set_started.strftime("%Y%m%d_%H%M%S"),
            view=self.view,
            started_at=self._set_started,
            ended_at=datetime.now(),
            reps=self._reps,
        )
        self._reps = []
        self._set_started = None
        return report

    def process(self, frame_bgr: np.ndarray, t: float) -> FrameResult:
        frame_index = self._frame_index
        self._frame_index += 1
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pose = self._tracker.update(rgb)
        points = scores = measurements = None
        if pose is None:
            self._smoother.reset()
        else:
            scores = pose.scores
            points = self._smoother.update(pose.keypoints, scores)
            measurements = self._extractor.measure(points, scores, t)

        update = self._counter.update(frame_index, t, measurements)
        if update.new_bottom and points is not None:
            self._bottom = _Bottom(frame_bgr, points.copy(), scores.copy())

        live = live_issues(measurements, self.view, self._cfg.rules) if self._counter.in_squat else []
        leg = measurements.leg if measurements is not None else None

        rep_report = None
        if update.completed is not None:
            rep_report = self._report_rep(update.completed, t)

        if update.phase is not Phase.STANDING and self._highlight.segments:
            self._highlight = _Highlight()
        highlight = {s for key in live for s in segments_for(key, leg)}
        if t < self._highlight.until:
            highlight.update(self._highlight.segments)

        set_report = self.end_set() if update.set_ended else None
        height, width = frame_bgr.shape[:2]
        return FrameResult(
            frame_index=frame_index,
            width=width,
            height=height,
            pose=pose,
            points=points,
            scores=scores,
            measurements=measurements,
            phase=update.phase,
            rep_count=self.rep_count,
            live=live,
            highlight=sorted(highlight),
            rep=rep_report,
            set_report=set_report,
            discarded=update.discarded,
        )

    def _report_rep(self, rep: Rep, t: float) -> RepReport:
        checks = evaluate_rep(rep, self.view, self._cfg.rules)
        failed_segments = sorted({s for c in checks if c.failed for s in segments_for(c.key, rep.bottom.leg)})
        keyframe = None
        if self._bottom is not None:
            image = draw_pose(
                self._bottom.frame, self._bottom.points, self._bottom.scores, self._min_score, failed_segments
            )
            image = resize_to_width(image, self._cfg.feedback.keyframe_width)
            keyframe = encode_jpeg(image, self._cfg.feedback.keyframe_jpeg_quality)
        self._bottom = None
        self._highlight = _Highlight(failed_segments, t + self._cfg.feedback.highlight_sec)
        if self._set_started is None:
            self._set_started = datetime.now() - timedelta(seconds=max(0.0, t - rep.start_time))
        report = RepReport(rep, checks, keyframe)
        self._reps.append(report)
        return report
