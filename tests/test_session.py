import json
from datetime import datetime

from deepsquat.analyzer import RepReport, SetReport
from deepsquat.angles import Measurements
from deepsquat.coach import CoachResult, rule_based_report
from deepsquat.rep_counter import Rep
from deepsquat.rules import evaluate_rep
from deepsquat.session import save_session


def make_report(config):
    rep = Rep(1, 120, 168, 210, 4.0, 7.0, 82.4, Measurements(82.4, 70.0, 38.1, 0.05, None, "left"), None)
    started = datetime(2026, 12, 13, 16, 0, 0)
    return SetReport(
        "20261213_160000", "side", started, started, [RepReport(rep, evaluate_rep(rep, "side", config.rules), b"jpeg")]
    )


def test_save_session_writes_record(config, tmp_path):
    report = make_report(config)
    coach = CoachResult(rule_based_report(report), "rules", "키가 없습니다")
    path = save_session(report, coach, tmp_path, save_keyframes=False)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "20261213_160000.json"
    assert data["view"] == "side"
    assert data["reps"][0]["min_knee_angle"] == 82.4
    assert data["reps"][0]["checks"] == {"depth": "pass", "torso_lean": "pass"}
    assert data["reps"][0]["verdict"] == "pass"
    assert (data["pass_count"], data["unknown_count"]) == (1, 0)
    assert data["coach"]["source"] == "rules"
    assert not (tmp_path / "sessions" / report.set_id).exists()


def test_save_session_with_keyframes(config, tmp_path):
    report = make_report(config)
    save_session(report, None, tmp_path, save_keyframes=True)
    assert (tmp_path / "sessions" / report.set_id / "rep_01.jpg").read_bytes() == b"jpeg"
