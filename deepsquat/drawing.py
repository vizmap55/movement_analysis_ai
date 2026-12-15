from __future__ import annotations

import base64
from collections.abc import Iterable

import cv2
import numpy as np

from deepsquat.keypoints import SKELETON, Segment, normalize_segment

BONE_COLOR = (250, 236, 222)
JOINT_COLOR = (176, 108, 43)
ERROR_COLOR = (59, 56, 229)
REFERENCE_WIDTH = 640


def _scale(frame: np.ndarray) -> float:
    return max(1.0, frame.shape[1] / REFERENCE_WIDTH)


def draw_pose(
    frame: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    min_score: float,
    highlight: Iterable[Segment] = (),
) -> np.ndarray:
    canvas = frame.copy()
    marked = {normalize_segment(s) for s in highlight}
    unit = _scale(canvas)
    bone = max(2, round(3 * unit))
    for a, b in SKELETON:
        if scores[a] < min_score or scores[b] < min_score:
            continue
        p1 = tuple(int(v) for v in keypoints[a])
        p2 = tuple(int(v) for v in keypoints[b])
        if normalize_segment((a, b)) in marked:
            cv2.line(canvas, p1, p2, ERROR_COLOR, bone * 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, p1, p2, BONE_COLOR, bone, cv2.LINE_AA)
    radius = max(3, round(4 * unit))
    for (x, y), score in zip(keypoints, scores, strict=True):
        if score >= min_score:
            cv2.circle(canvas, (int(x), int(y)), radius, JOINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(x), int(y)), radius, BONE_COLOR, 1, cv2.LINE_AA)
    return canvas


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] <= width:
        return frame
    height = round(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG 인코딩에 실패했습니다.")
    return buffer.tobytes()


def jpeg_data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
