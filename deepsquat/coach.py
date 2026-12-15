from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import dataclass

from pydantic import BaseModel

from deepsquat.analyzer import RepReport, SetReport
from deepsquat.config import CoachConfig, RulesConfig
from deepsquat.rules import CUES, DEPTH, FAIL, KNEE_VALGUS, PASS, TITLES, TORSO_LEAN, UNKNOWN

log = logging.getLogger(__name__)

RULES_SOURCE = "rules"
GEMINI_SOURCE = "gemini"
MILLISECONDS = 1000
KEYFRAME_PRIORITY = {FAIL: 0, UNKNOWN: 1, PASS: 2}
CAMERA_TIP = "몸 전체가 화면에 보이는지 카메라 위치를 확인하고 다음 세트를 해 보세요."

SYSTEM_PROMPT = f"""너는 혼자 운동하는 사람의 맨몸 스쿼트 자세를 봐 주는 트레이너다.
규칙:
- 함께 받은 측정값과 규칙 판정 결과를 근거로 설명한다. 이미지에서 확인되지 않는 내용은 추측하지 않는다.
- 판정 결과가 {UNKNOWN}인 항목은 관절이 보이지 않아 판정하지 못한 것이다. 통과나 실패로 추측하지 않는다.
- 의학적 진단, 부상 예측, 통증 원인 판단은 하지 않는다.
- 한국어 존댓말로, 짧고 바로 따라 할 수 있는 문장을 쓴다.
- reps에는 교정이 필요한 반복만 넣는다. 모든 반복이 통과했다면 빈 배열로 둔다.
- issues에는 {DEPTH}, {TORSO_LEAN}, {KNEE_VALGUS} 중 해당하는 키만 넣는다.
- explanation에는 무엇이 기준을 벗어났는지와 그것이 왜 중요한지를, cue에는 다음 반복에서 할 동작 하나를 쓴다.
- next_set_tip에는 다음 세트에서 집중할 한 가지를 쓴다."""


class CoachRep(BaseModel):
    rep: int
    issues: list[str]
    explanation: str
    cue: str


class CoachReport(BaseModel):
    summary: str
    reps: list[CoachRep]
    next_set_tip: str


@dataclass(frozen=True)
class CoachResult:
    report: CoachReport
    source: str
    note: str | None = None


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def rep_payload(rep_report: RepReport) -> dict:
    rep = rep_report.rep
    return {
        "rep": rep.index,
        "verdict": rep_report.verdict,
        "min_knee_angle": _round(rep.min_knee_angle, 1),
        "torso_lean_at_bottom": _round(rep.bottom.torso_lean, 1),
        "hip_below_knee_at_bottom": _round(rep.bottom.hip_below_knee, 3),
        "min_knee_ankle_ratio": _round(rep.min_knee_ankle_ratio, 3),
        "checks": {
            check.key: {
                "result": check.verdict,
                "value": _round(check.value, 3),
                "threshold": check.threshold,
            }
            for check in rep_report.checks
        },
    }


def set_payload(report: SetReport, rules: RulesConfig) -> dict:
    criteria = {
        DEPTH: f"측면. 가장 낮은 지점에서 (엉덩이 y - 무릎 y) / 허벅지 길이 >= {rules.depth.min_hip_below_knee}",
        TORSO_LEAN: f"측면. 가장 낮은 지점에서 상체와 수직선 사이 각도 <= {rules.torso_lean.max_deg}도",
        KNEE_VALGUS: f"정면. 반복 중 (무릎 간격 / 발목 간격)의 최솟값 >= {rules.knee_valgus.min_knee_ankle_ratio}",
    }
    return {
        "view": report.view,
        "rep_count": len(report.reps),
        "pass_count": report.pass_count,
        "unknown_count": report.unknown_count,
        "criteria": criteria,
        "reps": [rep_payload(rep) for rep in report.reps],
    }


def select_keyframes(report: SetReport, limit: int) -> list[RepReport]:
    with_images = [rep for rep in report.reps if rep.keyframe_jpeg is not None]
    ordered = sorted(with_images, key=lambda rep: (KEYFRAME_PRIORITY[rep.verdict], rep.rep.index))
    return sorted(ordered[:limit], key=lambda rep: rep.rep.index)


def rule_based_report(report: SetReport) -> CoachReport:
    total = len(report.reps)
    failures = Counter(check.key for rep in report.reps for check in rep.failed)
    reps = [
        CoachRep(
            rep=rep.rep.index,
            issues=[check.key for check in rep.failed],
            explanation=" ".join(check.detail for check in rep.failed),
            cue=rep.failed[0].cue,
        )
        for rep in report.reps
        if rep.failed
    ]
    if failures:
        key, count = failures.most_common(1)[0]
        summary = (
            f"{total}회 중 {report.pass_count}회가 기준을 통과했어요. "
            f"가장 자주 나온 문제는 '{TITLES[key]}'({count}회)예요."
        )
        tip = CUES[key]
    elif report.pass_count == total:
        summary = f"{total}회 모두 기준을 통과했어요. 지금 자세를 그대로 유지하세요."
        tip = "같은 속도와 깊이로 다음 세트도 이어가 보세요."
    else:
        summary = f"{total}회 중 {report.pass_count}회가 기준을 통과했어요."
        tip = CAMERA_TIP
    if report.unknown_count:
        summary += f" {report.unknown_count}회는 판정하지 못했어요."
    return CoachReport(summary=summary, reps=reps, next_set_tip=tip)


class GeminiCoach:
    def __init__(self, config: CoachConfig, api_key: str) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._config = config
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(config.timeout_sec * MILLISECONDS)),
        )

    def generate(self, report: SetReport, rules: RulesConfig) -> CoachReport:
        types = self._types
        keyframes = select_keyframes(report, self._config.max_keyframes)
        captions = [
            f"이미지 {i}: {rep.rep.index}번째 반복의 가장 낮은 지점" for i, rep in enumerate(keyframes, start=1)
        ]
        prompt = (
            "방금 끝난 스쿼트 세트의 측정값입니다.\n"
            f"{json.dumps(set_payload(report, rules), ensure_ascii=False, indent=2)}\n\n"
            "이미지에는 관절 선이 그려져 있고, 빨간 선은 기준을 벗어난 부위입니다.\n" + "\n".join(captions)
        )
        parts = [types.Part.from_text(text=prompt)]
        parts += [types.Part.from_bytes(data=rep.keyframe_jpeg, mime_type="image/jpeg") for rep in keyframes]
        response = self._client.models.generate_content(
            model=self._config.model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=CoachReport,
            ),
        )
        if isinstance(response.parsed, CoachReport):
            return response.parsed
        return CoachReport.model_validate_json(response.text)


@dataclass(frozen=True)
class CoachSetup:
    coach: GeminiCoach | None
    reason: str | None

    @property
    def available(self) -> bool:
        return self.coach is not None


def create_coach(config: CoachConfig) -> CoachSetup:
    if not config.enabled:
        return CoachSetup(None, "설정에서 AI 코칭이 꺼져 있어 규칙 기반 요약을 보여 줍니다.")
    api_key = os.environ.get(config.api_key_env, "").strip()
    if not api_key:
        return CoachSetup(None, f"{config.api_key_env}가 없어 규칙 기반 요약을 보여 줍니다.")
    try:
        return CoachSetup(GeminiCoach(config, api_key), None)
    except Exception as error:
        log.warning("Gemini 클라이언트를 만들지 못했습니다: %s", error)
        return CoachSetup(None, "Gemini 클라이언트를 만들지 못해 규칙 기반 요약을 보여 줍니다.")


def run_coaching(report: SetReport, setup: CoachSetup, rules: RulesConfig) -> CoachResult:
    if setup.coach is None:
        return CoachResult(rule_based_report(report), RULES_SOURCE, setup.reason)
    try:
        return CoachResult(setup.coach.generate(report, rules), GEMINI_SOURCE)
    except Exception as error:
        log.warning("AI 코칭 호출에 실패했습니다: %s", error)
        note = f"AI 코칭 호출에 실패해 규칙 기반 요약으로 대신합니다 ({type(error).__name__})."
        return CoachResult(rule_based_report(report), RULES_SOURCE, note)
