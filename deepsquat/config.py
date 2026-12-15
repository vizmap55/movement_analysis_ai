from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from deepsquat.keypoints import NUM_KEYPOINTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
VIEWS = ("side", "front")
PROVIDERS = ("gemini",)
MAX_PORT = 65535
MAX_ANGLE = 180.0
MAX_IMAGE_QUALITY = 100

LIMITS = (
    ("server.port", 1, MAX_PORT),
    ("capture.frame_width", 1, None),
    ("capture.jpeg_quality", 0.0, 1.0),
    ("models.detector_threshold", 0.0, 1.0),
    ("models.detect_every_n_frames", 1, None),
    ("models.keypoint_min_score", 0.0, 1.0),
    ("models.track_box_padding", 0.0, None),
    ("models.min_tracked_keypoints", 1, NUM_KEYPOINTS),
    ("smoothing.ema_alpha", 0.0, 1.0),
    ("smoothing.side_switch_margin", 0.0, None),
    ("smoothing.front_reference_decay_per_sec", 0.0, None),
    ("smoothing.front_foot_move_ratio", 0.0, None),
    ("smoothing.front_settle_sec", 0.0, None),
    ("rep_counter.ascend_margin", 0.0, None),
    ("rep_counter.set_end_idle_sec", 0.0, None),
    ("rep_counter.lost_person_reset_sec", 0.0, None),
    ("rules.depth.min_hip_below_knee", -1.0, 1.0),
    ("rules.torso_lean.max_deg", 0.0, MAX_ANGLE),
    ("rules.knee_valgus.min_knee_ankle_ratio", 0.0, None),
    ("feedback.highlight_sec", 0.0, None),
    ("feedback.keyframe_width", 1, None),
    ("feedback.keyframe_jpeg_quality", 0, MAX_IMAGE_QUALITY),
    ("coach.max_keyframes", 0, None),
    ("coach.timeout_sec", 0.0, None),
)
POSITIVE = ("smoothing.ema_alpha", "smoothing.front_foot_move_ratio", "coach.timeout_sec")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    open_browser: bool


@dataclass(frozen=True)
class CaptureConfig:
    view: str
    frame_width: int
    jpeg_quality: float
    mirror_webcam: bool


@dataclass(frozen=True)
class ModelConfig:
    device: str
    pose_fp16: bool
    detector: str
    detector_threshold: float
    detect_every_n_frames: int
    pose: str
    keypoint_min_score: float
    track_box_padding: float
    min_tracked_keypoints: int


@dataclass(frozen=True)
class SmoothingConfig:
    ema_alpha: float
    side_switch_margin: float
    front_reference_decay_per_sec: float
    front_foot_move_ratio: float
    front_settle_sec: float


@dataclass(frozen=True)
class RepCounterConfig:
    descend_knee_angle: float
    standing_knee_angle: float
    ascend_margin: float
    min_rep_depth_angle: float
    set_end_idle_sec: float
    lost_person_reset_sec: float


@dataclass(frozen=True)
class DepthRule:
    enabled: bool
    min_hip_below_knee: float


@dataclass(frozen=True)
class TorsoLeanRule:
    enabled: bool
    max_deg: float


@dataclass(frozen=True)
class KneeValgusRule:
    enabled: bool
    min_knee_ankle_ratio: float


@dataclass(frozen=True)
class RulesConfig:
    depth: DepthRule
    torso_lean: TorsoLeanRule
    knee_valgus: KneeValgusRule


@dataclass(frozen=True)
class FeedbackConfig:
    highlight_sec: float
    keyframe_width: int
    keyframe_jpeg_quality: int


@dataclass(frozen=True)
class CoachConfig:
    enabled: bool
    provider: str
    model: str
    api_key_env: str
    max_keyframes: int
    timeout_sec: float


@dataclass(frozen=True)
class LoggingConfig:
    save_session: bool
    output_dir: str
    save_keyframes: bool


@dataclass(frozen=True)
class Config:
    server: ServerConfig
    capture: CaptureConfig
    models: ModelConfig
    smoothing: SmoothingConfig
    rep_counter: RepCounterConfig
    rules: RulesConfig
    feedback: FeedbackConfig
    coach: CoachConfig
    logging: LoggingConfig

    def with_view(self, view: str) -> Config:
        validate_view(view)
        return dataclasses.replace(self, capture=dataclasses.replace(self.capture, view=view))

    def output_path(self) -> Path:
        path = Path(self.logging.output_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path


def validate_view(view: str) -> None:
    if view not in VIEWS:
        raise ConfigError(f"촬영 방향은 {VIEWS} 중 하나여야 합니다: {view!r}")


def _build(cls: type, data: Any, section: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"설정 '{section}' 항목은 키-값 묶음이어야 합니다.")
    hints = get_type_hints(cls)
    names = [field.name for field in dataclasses.fields(cls)]
    missing = [name for name in names if name not in data]
    unknown = [key for key in data if key not in names]
    if missing:
        raise ConfigError(f"설정 '{section}'에 빠진 값이 있습니다: {', '.join(missing)}")
    if unknown:
        raise ConfigError(f"설정 '{section}'에 알 수 없는 값이 있습니다: {', '.join(unknown)}")
    values = {}
    for name in names:
        hint = hints[name]
        value = data[name]
        path = f"{section}.{name}"
        if dataclasses.is_dataclass(hint):
            values[name] = _build(hint, value, path)
        else:
            values[name] = _coerce(hint, value, path)
    return cls(**values)


def _coerce(hint: type, value: Any, path: str) -> Any:
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"설정 '{path}'는 true 또는 false여야 합니다.")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"설정 '{path}'는 숫자여야 합니다.")
        return float(value)
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"설정 '{path}'는 정수여야 합니다.")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"설정 '{path}'는 문자열이어야 합니다.")
        return value
    return value


def _value(config: Config, path: str) -> Any:
    return reduce(getattr, path.split("."), config)


def _check_limits(config: Config) -> None:
    for path, low, high in LIMITS:
        value = _value(config, path)
        if value < low or (high is not None and value > high):
            allowed = f"{low}~{high} 사이" if high is not None else f"{low} 이상"
            raise ConfigError(f"설정 '{path}'는 {allowed}여야 합니다: {value}")
    for path in POSITIVE:
        value = _value(config, path)
        if value <= 0:
            raise ConfigError(f"설정 '{path}'는 0보다 커야 합니다: {value}")


def _check_rep_angles(config: Config) -> None:
    rep = config.rep_counter
    if not 0.0 <= rep.min_rep_depth_angle < rep.descend_knee_angle < rep.standing_knee_angle <= MAX_ANGLE:
        raise ConfigError(
            f"rep_counter 각도는 0 ≤ min_rep_depth_angle < descend_knee_angle < standing_knee_angle ≤ {MAX_ANGLE:.0f} "
            f"순서여야 합니다. 지금 값: {rep.min_rep_depth_angle}, {rep.descend_knee_angle}, {rep.standing_knee_angle}"
        )


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {path}")
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    config = _build(Config, data, "config")
    validate_view(config.capture.view)
    if config.coach.provider not in PROVIDERS:
        raise ConfigError(f"coach.provider는 {PROVIDERS} 중 하나여야 합니다: {config.coach.provider!r}")
    _check_limits(config)
    _check_rep_angles(config)
    return config
