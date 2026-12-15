import dataclasses

import pytest

from deepsquat.angles import Measurements
from deepsquat.rep_counter import Rep
from deepsquat.rules import evaluate_rep, live_issues, segments_for


def make_rep(hip_below=0.1, lean=30.0, ratio=None, leg="left") -> Rep:
    bottom = Measurements(80.0, 70.0, lean, hip_below, None, leg)
    return Rep(1, 0, 10, 20, 0.0, 1.0, 80.0, bottom, ratio)


def by_key(results):
    return {r.key: r for r in results}


@pytest.mark.parametrize(("value", "passed"), [(0.0, True), (0.2, True), (-0.01, False)])
def test_depth_boundary(config, value, passed):
    assert by_key(evaluate_rep(make_rep(hip_below=value), "side", config.rules))["depth"].passed is passed


@pytest.mark.parametrize(("value", "passed"), [(45.0, True), (44.9, True), (45.1, False)])
def test_torso_lean_boundary(config, value, passed):
    assert by_key(evaluate_rep(make_rep(lean=value), "side", config.rules))["torso_lean"].passed is passed


@pytest.mark.parametrize(("value", "passed"), [(0.8, True), (1.2, True), (0.79, False)])
def test_knee_valgus_boundary(config, value, passed):
    assert by_key(evaluate_rep(make_rep(ratio=value), "front", config.rules))["knee_valgus"].passed is passed


def test_view_selects_checks(config):
    rep = make_rep(ratio=0.5)
    assert set(by_key(evaluate_rep(rep, "side", config.rules))) == {"depth", "torso_lean"}
    assert set(by_key(evaluate_rep(rep, "front", config.rules))) == {"knee_valgus"}


def test_disabled_rule_is_skipped(config):
    rules = dataclasses.replace(config.rules, torso_lean=dataclasses.replace(config.rules.torso_lean, enabled=False))
    assert set(by_key(evaluate_rep(make_rep(), "side", rules))) == {"depth"}


def test_missing_measurement_is_unknown_not_pass(config):
    results = by_key(evaluate_rep(make_rep(lean=None), "side", config.rules))
    torso = results["torso_lean"]
    assert torso.verdict == "unknown"
    assert not torso.passed and not torso.failed
    assert torso.value is None
    assert torso.cue == ""
    assert "보이지 않아" in torso.detail
    assert results["depth"].verdict == "pass"
    assert evaluate_rep(make_rep(ratio=None), "front", config.rules)[0].verdict == "unknown"


@pytest.mark.parametrize(
    ("threshold", "value", "passed", "text"),
    [
        (0.0, -0.32, False, "기준 높이(무릎 높이)보다 허벅지 길이의 32% 높았어요"),
        (0.0, 0.05, True, "기준 높이(무릎 높이)까지 내려갔어요"),
        (0.1, 0.05, False, "기준 높이(무릎보다 허벅지 길이의 10% 아래)보다 허벅지 길이의 5% 높았어요"),
        (-0.05, -0.03, True, "기준 높이(무릎보다 허벅지 길이의 5% 위)까지 내려갔어요"),
        (0.0, -0.001, False, "허벅지 길이의 1% 높았어요"),
    ],
)
def test_depth_detail_follows_threshold(config, threshold, value, passed, text):
    rules = dataclasses.replace(
        config.rules, depth=dataclasses.replace(config.rules.depth, min_hip_below_knee=threshold)
    )
    result = by_key(evaluate_rep(make_rep(hip_below=value), "side", rules))["depth"]
    assert result.passed is passed
    assert text in result.detail


def test_failed_check_has_cue_and_numbers(config):
    result = by_key(evaluate_rep(make_rep(lean=52.4), "side", config.rules))["torso_lean"]
    assert "52°" in result.detail
    assert result.cue
    assert by_key(evaluate_rep(make_rep(lean=20.0), "side", config.rules))["torso_lean"].cue == ""


def test_segments_for():
    assert segments_for("depth", "left") == ((11, 13),)
    assert segments_for("torso_lean", "right") == ((6, 12),)
    assert set(segments_for("knee_valgus", None)) == {(11, 13), (13, 15), (12, 14), (14, 16)}
    assert segments_for("depth", None) == ()


def test_live_issues(config):
    leaning = Measurements(100.0, 80.0, 60.0, -0.3, None, "left")
    upright = Measurements(100.0, 80.0, 20.0, -0.3, None, "left")
    collapsing = Measurements(100.0, None, None, None, 0.6, None)
    assert live_issues(leaning, "side", config.rules) == ["torso_lean"]
    assert live_issues(upright, "side", config.rules) == []
    assert live_issues(collapsing, "front", config.rules) == ["knee_valgus"]
    assert live_issues(None, "side", config.rules) == []
