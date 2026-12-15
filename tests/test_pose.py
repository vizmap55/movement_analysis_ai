import numpy as np
import pytest

from deepsquat.pose import PersonTracker, box_iou
from tests.synthetic import FakePoseModel, side_pose


def test_box_iou():
    a = np.array([0, 0, 10, 10], dtype=np.float32)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, np.array([20, 20, 30, 30])) == 0.0
    assert box_iou(a, np.array([5, 0, 15, 10])) == pytest.approx(50 / 150)


def test_detects_every_n_frames(config, blank_frame):
    model = FakePoseModel([side_pose(170.0)])
    tracker = PersonTracker(model, config.models)
    frames = config.models.detect_every_n_frames * 3
    for _ in range(frames):
        assert tracker.update(blank_frame) is not None
    assert model.detect_calls == 3
    assert model.estimate_calls == frames


def test_picks_largest_person_first(config, blank_frame):
    boxes = np.array([[0, 0, 50, 50], [100, 100, 600, 700], [10, 10, 80, 90]], dtype=np.float32)
    model = FakePoseModel([side_pose(170.0)], boxes=boxes)
    result = PersonTracker(model, config.models).update(blank_frame)
    assert result.box.tolist() == boxes[1].tolist()


def test_no_person_returns_none_and_redetects(config, blank_frame):
    model = FakePoseModel([side_pose(170.0)], boxes=np.zeros((0, 4), dtype=np.float32))
    tracker = PersonTracker(model, config.models)
    assert tracker.update(blank_frame) is None
    assert tracker.update(blank_frame) is None
    assert model.detect_calls == 2


def test_too_few_keypoints_forces_detection(config, blank_frame):
    points, scores = side_pose(170.0)
    scores[:] = 0.0
    model = FakePoseModel([(points, scores)])
    tracker = PersonTracker(model, config.models)
    assert tracker.update(blank_frame) is None
    tracker.update(blank_frame)
    assert model.detect_calls == 2
