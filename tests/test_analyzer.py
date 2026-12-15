import cv2
import numpy as np

from deepsquat.analyzer import SquatAnalyzer
from deepsquat.keypoints import Kp
from deepsquat.rep_counter import Phase
from tests.synthetic import FakePoseModel, front_pose, scale_pose, side_pose, squat_angles

FPS = 30.0


def run(analyzer, frame, count, start=0):
    return [analyzer.process(frame, i / FPS) for i in range(start, start + count)]


def side_squat(bottom, lean):
    angles = squat_angles(bottom)
    lowest = min(angles)
    return [side_pose(a, torso_lean=lean * (180.0 - a) / (180.0 - lowest)) for a in angles]


def test_side_rep_with_torso_fault(config, blank_frame):
    poses = side_squat(45.0, 60.0)
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    results = run(analyzer, blank_frame, len(poses))
    reps = [r.rep for r in results if r.rep]
    assert len(reps) == 1
    checks = {c.key: c.passed for c in reps[0].checks}
    assert checks == {"depth": True, "torso_lean": False}
    assert not reps[0].passed
    keyframe = cv2.imdecode(np.frombuffer(reps[0].keyframe_jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert keyframe.shape[1] <= config.feedback.keyframe_width


def test_live_issue_and_red_segments(config, blank_frame):
    rest = int(config.feedback.highlight_sec * FPS) + 2
    poses = side_squat(45.0, 60.0) + [side_pose(178.0)] * rest
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    results = run(analyzer, blank_frame, len(poses))
    live = [r for r in results if r.live]
    assert live
    assert all(r.phase is not Phase.STANDING for r in live)
    assert all((5, 11) in r.highlight for r in live)
    done = next(i for i, r in enumerate(results) if r.rep)
    assert (5, 11) in results[done].highlight
    assert results[-1].highlight == []


def test_good_rep_passes_without_highlight(config, blank_frame):
    poses = side_squat(45.0, 20.0)
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    results = run(analyzer, blank_frame, len(poses))
    rep = next(r.rep for r in results if r.rep)
    assert rep.passed
    assert all(r.highlight == [] for r in results)


def test_front_valgus_fault(config, blank_frame):
    angles = squat_angles(80.0)
    poses = [front_pose(a, knee_ratio=0.6 if a < 120 else 1.0) for a in angles]
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "front")
    results = run(analyzer, blank_frame, len(poses))
    rep = next(r.rep for r in results if r.rep)
    assert {c.key: c.passed for c in rep.checks} == {"knee_valgus": False}
    assert any((13, 15) in r.highlight for r in results)


def test_front_walking_back_is_not_a_rep(config, blank_frame):
    far = 0.65
    walk = [scale_pose(front_pose(178.0), s) for s in np.linspace(1.0, far, int(3 * FPS))]
    stand = [scale_pose(front_pose(178.0), far)] * int(2 * FPS)
    squats = [scale_pose(front_pose(a), far) for a in squat_angles(80.0) + squat_angles(80.0)]
    analyzer = SquatAnalyzer(config, FakePoseModel(walk + stand + squats), "front")
    results = run(analyzer, blank_frame, len(walk) + len(stand) + len(squats))
    settled = len(walk) + len(stand)
    assert not any(r.rep for r in results[:settled])
    assert all(r.phase is Phase.STANDING for r in results[settled - 5 : settled])
    assert [r.rep.rep.index for r in results if r.rep] == [1, 2]


def test_hidden_joint_gives_unknown_verdict(config, blank_frame):
    poses = []
    for angle, (points, scores) in zip(squat_angles(45.0), side_squat(45.0, 70.0), strict=True):
        if angle < 100:
            scores = scores.copy()
            scores[Kp.L_SHOULDER] = 0.0
        poses.append((points, scores))
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    results = run(analyzer, blank_frame, len(poses))
    rep = next(r.rep for r in results if r.rep)
    assert {c.key: c.verdict for c in rep.checks} == {"depth": "pass", "torso_lean": "unknown"}
    assert rep.verdict == "unknown"
    assert not rep.passed
    assert rep.failed == []
    report = analyzer.end_set()
    assert (report.pass_count, report.unknown_count) == (0, 1)


def test_front_hidden_knee_is_not_a_pass(config, blank_frame):
    poses = []
    for angle in squat_angles(80.0):
        points, scores = front_pose(angle, knee_ratio=0.5 if angle < 120 else 1.0)
        scores = scores.copy()
        scores[Kp.R_KNEE] = 0.0
        poses.append((points, scores))
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "front")
    rep = next(r.rep for r in run(analyzer, blank_frame, len(poses)) if r.rep)
    assert [(c.key, c.verdict) for c in rep.checks] == [("knee_valgus", "unknown")]
    assert rep.verdict == "unknown"


def test_end_set_returns_report_and_resets(config, blank_frame):
    poses = side_squat(45.0, 20.0) + side_squat(45.0, 20.0)
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    run(analyzer, blank_frame, len(poses))
    report = analyzer.end_set()
    assert len(report.reps) == 2
    assert report.view == "side"
    assert report.pass_count == 2
    assert analyzer.rep_count == 0
    assert analyzer.end_set() is None


def test_idle_ends_set(config, blank_frame):
    poses = side_squat(45.0, 20.0)
    idle = int(config.rep_counter.set_end_idle_sec * FPS) + 5
    analyzer = SquatAnalyzer(config, FakePoseModel(poses + [side_pose(178.0)] * idle), "side")
    results = run(analyzer, blank_frame, len(poses) + idle)
    reports = [r.set_report for r in results if r.set_report]
    assert len(reports) == 1
    assert len(reports[0].reps) == 1


def test_set_view_ends_current_set(config, blank_frame):
    poses = side_squat(45.0, 20.0)
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    run(analyzer, blank_frame, len(poses))
    report = analyzer.set_view("front")
    assert report is not None and len(report.reps) == 1
    assert analyzer.view == "front"
    assert analyzer.rep_count == 0


def test_shallow_bend_does_not_warn(config, blank_frame):
    shallow = config.rep_counter.min_rep_depth_angle + 5
    poses = [side_pose(a, torso_lean=70.0) for a in squat_angles(shallow)]
    analyzer = SquatAnalyzer(config, FakePoseModel(poses), "side")
    results = run(analyzer, blank_frame, len(poses))
    assert all(r.live == [] for r in results)
    assert not any(r.rep for r in results)
