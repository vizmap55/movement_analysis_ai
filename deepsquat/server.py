from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from deepsquat.analyzer import FrameResult, RepReport, SetReport, SquatAnalyzer
from deepsquat.angles import Measurements
from deepsquat.coach import CoachResult, CoachSetup, create_coach, run_coaching
from deepsquat.config import VIEWS, Config, ConfigError
from deepsquat.drawing import jpeg_data_url
from deepsquat.keypoints import LEGS, SKELETON
from deepsquat.pose import PoseModel
from deepsquat.rep_counter import PHASE_LABELS
from deepsquat.rules import CHECKS_BY_VIEW, LIVE_MESSAGES, TITLES, enabled_checks
from deepsquat.session import save_session

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"
MILLISECONDS = 1000


class WebFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _num(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def metrics_payload(m: Measurements | None) -> dict | None:
    if m is None:
        return None
    return {
        "knee_angle": _num(m.knee_angle, 1),
        "hip_angle": _num(m.hip_angle, 1),
        "torso_lean": _num(m.torso_lean, 1),
        "hip_below_knee": _num(m.hip_below_knee, 3),
        "knee_ankle_ratio": _num(m.knee_ankle_ratio, 3),
        "leg": m.leg,
    }


def frame_message(result: FrameResult, proc_ms: float) -> dict:
    keypoints = None
    if result.points is not None and result.scores is not None:
        keypoints = [
            [round(float(x), 1), round(float(y), 1), round(float(s), 3)]
            for (x, y), s in zip(result.points, result.scores, strict=True)
        ]
    return {
        "type": "frame",
        "w": result.width,
        "h": result.height,
        "keypoints": keypoints,
        "phase": result.phase.value,
        "rep_count": result.rep_count,
        "metrics": metrics_payload(result.measurements),
        "live": result.live,
        "highlight": [list(segment) for segment in result.highlight],
        "proc_ms": round(proc_ms, 1),
    }


def rep_message(report: RepReport) -> dict:
    rep = report.rep
    return {
        "type": "rep",
        "index": rep.index,
        "verdict": report.verdict,
        "min_knee_angle": _num(rep.min_knee_angle, 1),
        "duration_sec": round(rep.end_time - rep.start_time, 2),
        "checks": [
            {
                "key": check.key,
                "title": check.title,
                "verdict": check.verdict,
                "value": _num(check.value, 3),
                "threshold": check.threshold,
                "detail": check.detail,
                "cue": check.cue,
            }
            for check in report.checks
        ],
        "keyframe": jpeg_data_url(report.keyframe_jpeg) if report.keyframe_jpeg else None,
    }


def set_message(report: SetReport) -> dict:
    return {
        "type": "set_end",
        "set_id": report.set_id,
        "view": report.view,
        "rep_count": len(report.reps),
        "pass_count": report.pass_count,
        "unknown_count": report.unknown_count,
    }


def coach_message(report: SetReport, result: CoachResult, saved: Path | None, save_error: str | None = None) -> dict:
    return {
        "type": "coach",
        "set_id": report.set_id,
        "source": result.source,
        "note": result.note,
        "saved": str(saved) if saved else None,
        "save_error": save_error,
        **result.report.model_dump(),
    }


def client_config(config: Config, coach: CoachSetup) -> dict:
    rules = config.rules
    return {
        "view": config.capture.view,
        "views": list(VIEWS),
        "frame_width": config.capture.frame_width,
        "jpeg_quality": config.capture.jpeg_quality,
        "mirror_webcam": config.capture.mirror_webcam,
        "min_score": config.models.keypoint_min_score,
        "highlight_sec": config.feedback.highlight_sec,
        "skeleton": [list(map(int, s)) for s in SKELETON],
        "legs": {name: list(map(int, leg.joints)) for name, leg in LEGS.items()},
        "checks": {
            view: [{"key": key, "title": TITLES[key]} for key in enabled_checks(view, rules)] for view in CHECKS_BY_VIEW
        },
        "thresholds": {
            "depth": rules.depth.min_hip_below_knee,
            "torso_lean": rules.torso_lean.max_deg,
            "knee_valgus": rules.knee_valgus.min_knee_ankle_ratio,
            "standing_knee_angle": config.rep_counter.standing_knee_angle,
        },
        "live_messages": LIVE_MESSAGES,
        "phases": {phase.value: label for phase, label in PHASE_LABELS.items()},
        "coach": {
            "available": coach.available,
            "provider": config.coach.provider,
            "model": config.coach.model,
            "reason": coach.reason,
        },
    }


class Sender:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._lock = asyncio.Lock()
        self.closed = False

    async def send(self, message: dict) -> None:
        if self.closed:
            return
        async with self._lock:
            try:
                await self._websocket.send_text(json.dumps(message, ensure_ascii=False))
            except Exception:
                self.closed = True


class LiveSession:
    def __init__(self, config: Config, model: PoseModel, lock: threading.Lock) -> None:
        self.analyzer = SquatAnalyzer(config, model)
        self._lock = lock

    def process_jpeg(self, data: bytes, t: float) -> FrameResult | None:
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        with self._lock:
            return self.analyzer.process(frame, t)


def create_app(
    config: Config,
    model: PoseModel | None = None,
    coach: CoachSetup | None = None,
    on_ready: Callable[[], None] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.model is None:
            from deepsquat.pose import PoseEstimator

            log.info("관절 인식 모델을 불러오는 중입니다...")
            app.state.model = await asyncio.to_thread(PoseEstimator, config.models)
        if on_ready is not None:
            on_ready()
        yield
        if app.state.tasks:
            await asyncio.gather(*app.state.tasks, return_exceptions=True)

    app = FastAPI(title="DeepSquat", lifespan=lifespan)
    app.state.model = model
    app.state.coach = coach if coach is not None else create_coach(config.coach)
    app.state.lock = threading.Lock()
    app.state.tasks = set()

    async def finish_set(report: SetReport, sender: Sender) -> None:
        await sender.send(set_message(report))
        result = await asyncio.to_thread(run_coaching, report, app.state.coach, config.rules)
        saved = None
        save_error = None
        if config.logging.save_session:
            try:
                saved = await asyncio.to_thread(
                    save_session, report, result, config.output_path(), config.logging.save_keyframes
                )
            except Exception as error:
                log.exception("세트 기록을 저장하지 못했습니다.")
                save_error = f"세트 기록을 저장하지 못했습니다 ({type(error).__name__}). 저장 폴더를 확인하세요."
        await sender.send(coach_message(report, result, saved, save_error))

    def schedule(report: SetReport | None, sender: Sender) -> None:
        if report is None:
            return
        task = asyncio.create_task(finish_set(report, sender))
        app.state.tasks.add(task)
        task.add_done_callback(app.state.tasks.discard)

    async def handle_control(text: str, session: LiveSession, sender: Sender) -> None:
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            await sender.send({"type": "error", "message": "알 수 없는 요청입니다."})
            return
        kind = message.get("type")
        analyzer = session.analyzer
        if kind == "view":
            try:
                schedule(analyzer.set_view(message.get("view", "")), sender)
            except ConfigError as error:
                await sender.send({"type": "error", "message": str(error)})
                return
            await sender.send({"type": "status", "view": analyzer.view})
        elif kind == "end_set":
            report = analyzer.end_set()
            if report is None:
                await sender.send(
                    {"type": "notice", "message": "아직 끝낼 세트가 없어요. 스쿼트를 1회 이상 해 주세요."}
                )
            schedule(report, sender)
        elif kind == "reset":
            schedule(analyzer.end_set(), sender)
            analyzer.reset()
            await sender.send({"type": "status", "view": analyzer.view})
        else:
            await sender.send({"type": "error", "message": "알 수 없는 요청입니다."})

    @app.get("/api/config")
    def get_config() -> dict:
        return client_config(config, app.state.coach)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        session = LiveSession(config, app.state.model, app.state.lock)
        sender = Sender(websocket)
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    started = time.perf_counter()
                    result = await asyncio.to_thread(session.process_jpeg, data, time.monotonic())
                    if result is None:
                        await sender.send({"type": "error", "message": "프레임을 읽지 못했습니다."})
                        continue
                    await sender.send(frame_message(result, (time.perf_counter() - started) * MILLISECONDS))
                    if result.rep is not None:
                        await sender.send(rep_message(result.rep))
                    schedule(result.set_report, sender)
                elif message.get("text") is not None:
                    await handle_control(message["text"], session, sender)
        finally:
            sender.closed = True
            schedule(session.analyzer.end_set(), sender)

    app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="web")
    return app
