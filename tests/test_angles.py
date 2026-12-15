import numpy as np
import pytest

from deepsquat.angles import (
    KeypointSmoother,
    MeasurementExtractor,
    angle_at,
    foreshortening_angle,
    horizontal_gap_ratio,
    tilt_from_vertical,
)
from deepsquat.keypoints import Kp
from tests.synthetic import front_pose, scale_pose, side_pose


def test_angle_at_right_and_straight():
    assert angle_at(np.array([0, 1]), np.array([0, 0]), np.array([1, 0])) == pytest.approx(90.0)
    assert angle_at(np.array([-1, 0]), np.array([0, 0]), np.array([1, 0])) == pytest.approx(180.0)


def test_angle_at_degenerate_returns_none():
    assert angle_at(np.array([0, 0]), np.array([0, 0]), np.array([1, 0])) is None


def test_tilt_from_vertical_uses_image_coordinates():
    hip = np.array([0.0, 0.0])
    assert tilt_from_vertical(hip, np.array([0.0, -10.0])) == pytest.approx(0.0)
    assert tilt_from_vertical(hip, np.array([10.0, 0.0])) == pytest.approx(90.0)
    assert tilt_from_vertical(hip, np.array([10.0, -10.0])) == pytest.approx(45.0)


def test_foreshortening_angle():
    assert foreshortening_angle(1.0, 1.0) == pytest.approx(0.0)
    assert foreshortening_angle(0.5, 1.0) == pytest.approx(60.0)
    assert foreshortening_angle(-0.1, 1.0) == pytest.approx(90.0)
    assert foreshortening_angle(1.0, 0.0) is None


def test_horizontal_gap_ratio():
    ratio = horizontal_gap_ratio(np.array([10, 0]), np.array([90, 0]), np.array([0, 5]), np.array([100, 5]))
    assert ratio == pytest.approx(0.8)
    assert horizontal_gap_ratio(np.array([0, 0]), np.array([1, 0]), np.array([5, 0]), np.array([5, 9])) is None


@pytest.mark.parametrize("knee", [170.0, 120.0, 90.0, 60.0])
def test_side_measurements_match_synthetic_pose(config, knee):
    extractor = MeasurementExtractor("side", config.models.keypoint_min_score, config.smoothing)
    points, scores = side_pose(knee, torso_lean=30.0)
    m = extractor.measure(points, scores, 0.0)
    assert m.knee_angle == pytest.approx(knee, abs=0.01)
    assert m.torso_lean == pytest.approx(30.0, abs=0.01)
    assert m.leg == "left"
    assert m.knee_ankle_ratio is None


def test_hip_below_knee_sign(config):
    extractor = MeasurementExtractor("side", config.models.keypoint_min_score, config.smoothing)
    deep = extractor.measure(*side_pose(45.0), 0.0)
    shallow = extractor.measure(*side_pose(100.0), 0.0)
    assert deep.hip_below_knee > 0
    assert shallow.hip_below_knee < 0


def test_side_leg_selection_is_sticky(config):
    extractor = MeasurementExtractor("side", config.models.keypoint_min_score, config.smoothing)
    points, scores = side_pose(120.0, leg="right")
    assert extractor.measure(points, scores, 0.0).leg == "right"
    scores = scores.copy()
    scores[[Kp.L_SHOULDER, Kp.L_HIP, Kp.L_KNEE, Kp.L_ANKLE]] = (
        scores[Kp.R_HIP] + config.smoothing.side_switch_margin / 2
    )
    assert extractor.measure(points, scores, 0.1).leg == "right"
    scores[[Kp.L_SHOULDER, Kp.L_HIP, Kp.L_KNEE, Kp.L_ANKLE]] = 1.0
    scores[[Kp.R_SHOULDER, Kp.R_HIP, Kp.R_KNEE, Kp.R_ANKLE]] = 0.5
    assert extractor.measure(points, scores, 0.2).leg == "left"


def test_side_missing_joint_gives_none(config):
    extractor = MeasurementExtractor("side", config.models.keypoint_min_score, config.smoothing)
    points, scores = side_pose(120.0)
    scores[Kp.L_ANKLE] = 0.0
    scores[Kp.R_ANKLE] = 0.0
    m = extractor.measure(points, scores, 0.0)
    assert m.knee_angle is None
    assert m.torso_lean is not None


def test_front_estimates_knee_angle_after_standing_calibration(config):
    extractor = MeasurementExtractor("front", config.models.keypoint_min_score, config.smoothing)
    standing = extractor.measure(*front_pose(180.0), 0.0)
    assert standing.knee_angle == pytest.approx(180.0, abs=0.01)
    squat = extractor.measure(*front_pose(90.0, knee_ratio=0.7), 0.0)
    assert squat.knee_angle == pytest.approx(90.0, abs=0.01)
    assert squat.knee_ankle_ratio == pytest.approx(0.7, abs=0.01)
    assert squat.torso_lean is None


def test_front_reference_decays_over_time(config):
    extractor = MeasurementExtractor("front", config.models.keypoint_min_score, config.smoothing)
    extractor.measure(*front_pose(180.0), 0.0)
    later = extractor.measure(*front_pose(90.0), 2.0)
    assert 90.0 < later.knee_angle < 100.0
    recalibrated = extractor.measure(*front_pose(180.0), 2.1)
    assert recalibrated.knee_angle == pytest.approx(180.0, abs=0.01)


def test_front_feet_moving_recalibrates_reference(config):
    extractor = MeasurementExtractor("front", config.models.keypoint_min_score, config.smoothing)
    first = extractor.measure(*front_pose(180.0), 0.0)
    assert not first.feet_moved
    farther = extractor.measure(*scale_pose(front_pose(180.0), 0.7), 0.1)
    assert farther.feet_moved
    assert farther.knee_angle == pytest.approx(180.0, abs=0.01)
    settle = config.smoothing.front_settle_sec
    still = extractor.measure(*scale_pose(front_pose(180.0), 0.68), 0.1 + settle / 2)
    assert not still.feet_moved
    assert still.knee_angle == pytest.approx(180.0, abs=0.01)
    t = 0.2 + settle
    assert extractor.measure(*scale_pose(front_pose(180.0), 0.68), t).knee_angle == pytest.approx(180.0, abs=0.01)
    squat = extractor.measure(*scale_pose(front_pose(90.0), 0.68), t)
    assert not squat.feet_moved
    assert squat.knee_angle == pytest.approx(90.0, abs=0.01)


def test_front_small_ankle_jitter_is_not_a_step(config):
    extractor = MeasurementExtractor("front", config.models.keypoint_min_score, config.smoothing)
    points, scores = front_pose(180.0)
    extractor.measure(points, scores, 0.0)
    shin = float(points[Kp.L_ANKLE][1] - points[Kp.L_KNEE][1])
    jitter = points.copy()
    jitter[[Kp.L_ANKLE, Kp.R_ANKLE], 0] += 0.5 * config.smoothing.front_foot_move_ratio * shin
    assert not extractor.measure(jitter, scores, 0.1).feet_moved
    step = points.copy()
    step[Kp.L_ANKLE, 1] -= 2.0 * config.smoothing.front_foot_move_ratio * shin
    assert extractor.measure(step, scores, 0.2).feet_moved


def test_side_view_never_reports_feet_moved(config):
    extractor = MeasurementExtractor("side", config.models.keypoint_min_score, config.smoothing)
    extractor.measure(*side_pose(178.0), 0.0)
    assert not extractor.measure(*scale_pose(side_pose(178.0), 0.6), 0.1).feet_moved


def test_smoother_blends_and_snaps():
    smoother = KeypointSmoother(alpha=0.5, min_score=0.3)
    points = np.zeros((17, 2), dtype=np.float32)
    scores = np.full(17, 0.9, dtype=np.float32)
    smoother.update(points, scores)
    moved = points + 10.0
    result = smoother.update(moved, scores)
    assert result[0] == pytest.approx([5.0, 5.0])
    hidden = scores.copy()
    hidden[0] = 0.0
    smoother.update(moved + 100.0, hidden)
    result = smoother.update(np.full((17, 2), 50.0, dtype=np.float32), scores)
    assert result[0] == pytest.approx([50.0, 50.0])
