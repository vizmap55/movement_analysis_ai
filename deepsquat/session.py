from __future__ import annotations

import json
from pathlib import Path

from deepsquat.analyzer import SetReport
from deepsquat.coach import CoachResult


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def session_record(report: SetReport, coach: CoachResult | None) -> dict:
    reps = []
    for rep_report in report.reps:
        rep = rep_report.rep
        reps.append(
            {
                "index": rep.index,
                "start_frame": rep.start_frame,
                "bottom_frame": rep.bottom_frame,
                "end_frame": rep.end_frame,
                "duration_sec": round(rep.end_time - rep.start_time, 2),
                "min_knee_angle": _round(rep.min_knee_angle, 1),
                "torso_lean_at_bottom": _round(rep.bottom.torso_lean, 1),
                "hip_below_knee_at_bottom": _round(rep.bottom.hip_below_knee, 3),
                "min_knee_ankle_ratio": _round(rep.min_knee_ankle_ratio, 3),
                "verdict": rep_report.verdict,
                "checks": {check.key: check.verdict for check in rep_report.checks},
            }
        )
    coach_record = None
    if coach is not None:
        coach_record = {"source": coach.source, "note": coach.note, **coach.report.model_dump()}
    return {
        "session_id": report.set_id,
        "view": report.view,
        "started_at": report.started_at.isoformat(timespec="seconds"),
        "ended_at": report.ended_at.isoformat(timespec="seconds"),
        "rep_count": len(report.reps),
        "pass_count": report.pass_count,
        "unknown_count": report.unknown_count,
        "reps": reps,
        "coach": coach_record,
    }


def save_session(report: SetReport, coach: CoachResult | None, output_dir: Path, save_keyframes: bool) -> Path:
    sessions = output_dir / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    path = sessions / f"{report.set_id}.json"
    path.write_text(json.dumps(session_record(report, coach), ensure_ascii=False, indent=2), encoding="utf-8")
    if save_keyframes:
        folder = sessions / report.set_id
        folder.mkdir(exist_ok=True)
        for rep_report in report.reps:
            if rep_report.keyframe_jpeg is not None:
                (folder / f"rep_{rep_report.rep.index:02d}.jpg").write_bytes(rep_report.keyframe_jpeg)
    return path
