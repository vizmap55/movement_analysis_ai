import dataclasses
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from deepsquat.coach import CoachSetup
from deepsquat.server import create_app
from tests.synthetic import FakePoseModel, side_pose, squat_angles


@pytest.fixture
def jpeg():
    ok, buffer = cv2.imencode(".jpg", np.zeros((540, 960, 3), dtype=np.uint8))
    return buffer.tobytes()


def make_client(config, tmp_path, poses):
    logging = dataclasses.replace(config.logging, output_dir=str(tmp_path))
    config = dataclasses.replace(config, logging=logging)
    app = create_app(config, model=FakePoseModel(poses), coach=CoachSetup(None, "테스트용으로 AI 코칭을 껐습니다."))
    return TestClient(app)


def receive(ws):
    return json.loads(ws.receive_text())


def test_serves_page_and_config(config, tmp_path):
    with make_client(config, tmp_path, [side_pose(178.0)]) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "DeepSquat" in page.text
        assert page.headers["cache-control"] == "no-cache"
        assert client.get("/style.css").headers["cache-control"] == "no-cache"
        data = client.get("/api/config").json()
        assert data["view"] == config.capture.view
        assert [c["key"] for c in data["checks"]["side"]] == ["depth", "torso_lean"]
        assert data["coach"]["available"] is False


def test_frame_round_trip(config, tmp_path, jpeg):
    with make_client(config, tmp_path, [side_pose(178.0)]) as client, client.websocket_connect("/ws") as ws:
        ws.send_bytes(jpeg)
        message = receive(ws)
        assert message["type"] == "frame"
        assert len(message["keypoints"]) == 17
        assert message["phase"] == "standing"
        assert message["w"] == 960


def test_bad_frame_and_controls(config, tmp_path):
    with make_client(config, tmp_path, [side_pose(178.0)]) as client, client.websocket_connect("/ws") as ws:
        ws.send_bytes(b"not a jpeg")
        assert receive(ws)["type"] == "error"
        ws.send_text(json.dumps({"type": "view", "view": "front"}))
        assert receive(ws) == {"type": "status", "view": "front"}
        ws.send_text(json.dumps({"type": "end_set"}))
        assert receive(ws)["type"] == "notice"
        ws.send_text(json.dumps({"type": "view", "view": "top"}))
        assert receive(ws)["type"] == "error"


def test_full_set_over_websocket(config, tmp_path, jpeg):
    poses = [side_pose(a, torso_lean=60.0 if a < 120 else 10.0) for a in squat_angles(45.0)]
    with make_client(config, tmp_path, poses) as client, client.websocket_connect("/ws") as ws:
        rep = None
        for _ in poses:
            ws.send_bytes(jpeg)
            message = receive(ws)
            assert message["type"] == "frame"
            if message["rep_count"] == 1 and rep is None:
                rep = receive(ws)
        assert rep["type"] == "rep"
        assert rep["verdict"] == "fail"
        assert rep["keyframe"].startswith("data:image/jpeg;base64,")
        assert {c["key"]: c["verdict"] for c in rep["checks"]} == {"depth": "pass", "torso_lean": "fail"}

        ws.send_text(json.dumps({"type": "end_set"}))
        set_end = receive(ws)
        assert set_end["type"] == "set_end"
        assert (set_end["rep_count"], set_end["pass_count"], set_end["unknown_count"]) == (1, 0, 0)
        coach = receive(ws)
        assert coach["type"] == "coach"
        assert coach["source"] == "rules"
        assert coach["reps"][0]["issues"] == ["torso_lean"]
        assert coach["save_error"] is None
        saved = json.loads((tmp_path / "sessions" / f"{set_end['set_id']}.json").read_text(encoding="utf-8"))
        assert saved["reps"][0]["checks"]["torso_lean"] == "fail"


def test_save_failure_still_sends_coaching(config, tmp_path, jpeg):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a folder", encoding="utf-8")
    poses = [side_pose(a) for a in squat_angles(45.0)]
    with make_client(config, blocked, poses) as client, client.websocket_connect("/ws") as ws:
        for _ in poses:
            ws.send_bytes(jpeg)
            if receive(ws)["rep_count"] == 1:
                break
        assert receive(ws)["type"] == "rep"
        ws.send_text(json.dumps({"type": "end_set"}))
        assert receive(ws)["type"] == "set_end"
        coach = receive(ws)
        assert coach["type"] == "coach"
        assert coach["saved"] is None
        assert "저장하지 못했습니다" in coach["save_error"]
