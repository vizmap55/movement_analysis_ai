from __future__ import annotations

from dataclasses import dataclass

from deepsquat.angles import Measurements
from deepsquat.config import RulesConfig
from deepsquat.keypoints import LEGS, Segment, normalize_segment
from deepsquat.rep_counter import Rep

DEPTH = "depth"
TORSO_LEAN = "torso_lean"
KNEE_VALGUS = "knee_valgus"

PASS = "pass"
FAIL = "fail"
UNKNOWN = "unknown"

PERCENT = 100
MIN_SHOWN_PERCENT = 1

CHECKS_BY_VIEW = {
    "side": (DEPTH, TORSO_LEAN),
    "front": (KNEE_VALGUS,),
}

TITLES = {
    DEPTH: "앉는 깊이",
    TORSO_LEAN: "상체 기울기",
    KNEE_VALGUS: "무릎 모임",
}

CUES = {
    DEPTH: "엉덩이를 뒤로 빼면서 무릎 높이까지 조금 더 앉으세요.",
    TORSO_LEAN: "가슴을 들고 시선은 정면을 보세요.",
    KNEE_VALGUS: "무릎이 발끝과 같은 방향을 향하도록 바깥으로 밀어 주세요.",
}

LIVE_MESSAGES = {
    TORSO_LEAN: "상체가 너무 숙여지고 있어요",
    KNEE_VALGUS: "무릎이 안쪽으로 모이고 있어요",
}

UNKNOWN_DETAILS = {
    DEPTH: "가장 낮은 지점에서 엉덩이나 무릎이 보이지 않아 판정하지 못했어요.",
    TORSO_LEAN: "가장 낮은 지점에서 어깨나 엉덩이가 보이지 않아 판정하지 못했어요.",
    KNEE_VALGUS: "반복하는 동안 양쪽 무릎과 발목이 함께 보이지 않아 판정하지 못했어요.",
}


@dataclass(frozen=True)
class CheckResult:
    key: str
    verdict: str
    value: float | None
    threshold: float
    detail: str

    @property
    def title(self) -> str:
        return TITLES[self.key]

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    @property
    def failed(self) -> bool:
        return self.verdict == FAIL

    @property
    def cue(self) -> str:
        return CUES[self.key] if self.failed else ""


def enabled_checks(view: str, rules: RulesConfig) -> tuple[str, ...]:
    return tuple(key for key in CHECKS_BY_VIEW[view] if getattr(rules, key).enabled)


def segments_for(key: str, leg: str | None) -> tuple[Segment, ...]:
    if key == KNEE_VALGUS:
        pairs = []
        for side in LEGS.values():
            pairs += [(side.hip, side.knee), (side.knee, side.ankle)]
        return tuple(normalize_segment(p) for p in pairs)
    if leg is None:
        return ()
    side = LEGS[leg]
    if key == DEPTH:
        return (normalize_segment((side.hip, side.knee)),)
    if key == TORSO_LEAN:
        return (normalize_segment((side.shoulder, side.hip)),)
    return ()


def _verdict(passed: bool) -> str:
    return PASS if passed else FAIL


def _knee_level(value: float) -> str:
    percent = round(abs(value) * PERCENT)
    if percent == 0:
        return "무릎 높이"
    direction = "아래" if value > 0 else "위"
    return f"무릎보다 허벅지 길이의 {percent}% {direction}"


def _depth(value: float, threshold: float) -> CheckResult:
    passed = value >= threshold
    target = _knee_level(threshold)
    if passed:
        detail = f"가장 낮은 지점에서 엉덩이가 기준 높이({target})까지 내려갔어요."
    else:
        gap = max(MIN_SHOWN_PERCENT, round((threshold - value) * PERCENT))
        detail = f"가장 낮은 지점에서 엉덩이가 기준 높이({target})보다 허벅지 길이의 {gap}% 높았어요."
    return CheckResult(DEPTH, _verdict(passed), value, threshold, detail)


def _torso(value: float, threshold: float) -> CheckResult:
    passed = value <= threshold
    if passed:
        detail = f"가장 낮은 지점에서 상체가 {value:.0f}° 기울어 기준({threshold:.0f}° 이하) 안이에요."
    else:
        detail = f"가장 낮은 지점에서 상체가 {value:.0f}° 숙여졌어요. 기준은 {threshold:.0f}° 이하예요."
    return CheckResult(TORSO_LEAN, _verdict(passed), value, threshold, detail)


def _valgus(value: float, threshold: float) -> CheckResult:
    passed = value >= threshold
    if passed:
        detail = f"무릎 간격이 발목 간격의 {value:.2f}배 이상으로 유지됐어요."
    else:
        detail = f"무릎 간격이 발목 간격의 {value:.2f}배까지 좁아졌어요. 기준은 {threshold:.2f}배 이상이에요."
    return CheckResult(KNEE_VALGUS, _verdict(passed), value, threshold, detail)


JUDGES = {DEPTH: _depth, TORSO_LEAN: _torso, KNEE_VALGUS: _valgus}


def _thresholds(rules: RulesConfig) -> dict[str, float]:
    return {
        DEPTH: rules.depth.min_hip_below_knee,
        TORSO_LEAN: rules.torso_lean.max_deg,
        KNEE_VALGUS: rules.knee_valgus.min_knee_ankle_ratio,
    }


def evaluate_rep(rep: Rep, view: str, rules: RulesConfig) -> list[CheckResult]:
    values = {
        DEPTH: rep.bottom.hip_below_knee,
        TORSO_LEAN: rep.bottom.torso_lean,
        KNEE_VALGUS: rep.min_knee_ankle_ratio,
    }
    limits = _thresholds(rules)
    results = []
    for key in enabled_checks(view, rules):
        value = values[key]
        if value is None:
            results.append(CheckResult(key, UNKNOWN, None, limits[key], UNKNOWN_DETAILS[key]))
        else:
            results.append(JUDGES[key](value, limits[key]))
    return results


def live_issues(measurements: Measurements | None, view: str, rules: RulesConfig) -> list[str]:
    if measurements is None:
        return []
    checks = enabled_checks(view, rules)
    issues = []
    lean = measurements.torso_lean
    if TORSO_LEAN in checks and lean is not None and lean > rules.torso_lean.max_deg:
        issues.append(TORSO_LEAN)
    ratio = measurements.knee_ankle_ratio
    if KNEE_VALGUS in checks and ratio is not None and ratio < rules.knee_valgus.min_knee_ankle_ratio:
        issues.append(KNEE_VALGUS)
    return issues
