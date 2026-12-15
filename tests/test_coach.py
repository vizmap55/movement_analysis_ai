from datetime import datetime

import pytest

from deepsquat.analyzer import RepReport, SetReport
from deepsquat.angles import Measurements
from deepsquat.coach import (
    CoachReport,
    CoachSetup,
    create_coach,
    rule_based_report,
    run_coaching,
    select_keyframes,
    set_payload,
)
from deepsquat.rep_counter import Rep
from deepsquat.rules import evaluate_rep


def make_report(config, leans):
    reps = []
    for i, lean in enumerate(leans, start=1):
        rep = Rep(i, 0, 5, 10, 0.0, 1.0, 70.0, Measurements(70.0, 60.0, lean, 0.1, None, "left"), None)
        reps.append(RepReport(rep, evaluate_rep(rep, "side", config.rules), f"jpeg{i}".encode()))
    now = datetime(2026, 12, 13, 16, 0, 0)
    return SetReport("20261213_160000", "side", now, now, reps)


def test_rule_based_report_all_pass(config):
    report = rule_based_report(make_report(config, [20, 25, 30]))
    assert "3회 모두" in report.summary
    assert report.reps == []


def test_rule_based_report_lists_failures(config):
    report = rule_based_report(make_report(config, [20, 55, 60]))
    assert [r.rep for r in report.reps] == [2, 3]
    assert report.reps[0].issues == ["torso_lean"]
    assert "상체 기울기" in report.summary
    assert report.next_set_tip


def test_rule_based_report_counts_unknown_reps(config):
    report = make_report(config, [20, None, 25])
    assert (report.pass_count, report.unknown_count) == (2, 1)
    coach = rule_based_report(report)
    assert "모두" not in coach.summary
    assert "1회는 판정하지 못했어요" in coach.summary
    assert coach.reps == []


def test_rule_based_report_with_failure_and_unknown(config):
    coach = rule_based_report(make_report(config, [60, None]))
    assert [r.rep for r in coach.reps] == [1]
    assert "상체 기울기" in coach.summary
    assert "1회는 판정하지 못했어요" in coach.summary


def test_select_keyframes_prefers_failed(config):
    report = make_report(config, [20, 55, 25, 60, 30])
    chosen = select_keyframes(report, 3)
    assert [r.rep.index for r in chosen] == [1, 2, 4]


def test_select_keyframes_puts_unknown_after_failed(config):
    report = make_report(config, [20, None, 60, 25])
    assert [r.rep.index for r in select_keyframes(report, 2)] == [2, 3]
    assert [r.rep.index for r in select_keyframes(report, 1)] == [3]


def test_set_payload_contains_measurements(config):
    payload = set_payload(make_report(config, [20, 55, None]), config.rules)
    assert payload["rep_count"] == 3
    assert payload["unknown_count"] == 1
    assert payload["reps"][1]["verdict"] == "fail"
    assert payload["reps"][1]["checks"]["torso_lean"]["result"] == "fail"
    assert payload["reps"][1]["torso_lean_at_bottom"] == 55.0
    assert payload["reps"][2]["checks"]["torso_lean"] == {"result": "unknown", "value": None, "threshold": 45.0}


def test_create_coach_without_key(config, monkeypatch):
    monkeypatch.delenv(config.coach.api_key_env, raising=False)
    setup = create_coach(config.coach)
    assert not setup.available
    assert config.coach.api_key_env in setup.reason


class BrokenCoach:
    def generate(self, report, rules):
        raise TimeoutError("slow")


class StaticCoach:
    def generate(self, report, rules):
        return CoachReport(summary="좋아요", reps=[], next_set_tip="유지하세요")


@pytest.mark.parametrize(
    ("coach", "source", "has_note"),
    [(None, "rules", True), (BrokenCoach(), "rules", True), (StaticCoach(), "gemini", False)],
)
def test_run_coaching_falls_back(config, coach, source, has_note):
    setup = CoachSetup(coach, None if coach else "키가 없습니다")
    result = run_coaching(make_report(config, [20, 55]), setup, config.rules)
    assert result.source == source
    assert (result.note is not None) is has_note
