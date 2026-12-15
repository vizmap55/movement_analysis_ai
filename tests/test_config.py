import pytest
import yaml

from deepsquat.config import DEFAULT_CONFIG_PATH, ConfigError, load_config


def write_config(tmp_path, mutate):
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_default_config_loads(config):
    assert config.capture.view in ("side", "front")
    assert config.rep_counter.descend_knee_angle < config.rep_counter.standing_knee_angle
    assert config.rules.torso_lean.max_deg == 45.0
    assert config.rules.knee_valgus.min_knee_ankle_ratio == 0.8
    assert config.coach.provider == "gemini"


def test_missing_value_is_reported(tmp_path):
    path = write_config(tmp_path, lambda d: d["rules"]["torso_lean"].pop("max_deg"))
    with pytest.raises(ConfigError, match="max_deg"):
        load_config(path)


def test_unknown_value_is_reported(tmp_path):
    path = write_config(tmp_path, lambda d: d["models"].update(extra=1))
    with pytest.raises(ConfigError, match="extra"):
        load_config(path)


def test_wrong_type_is_reported(tmp_path):
    path = write_config(tmp_path, lambda d: d["rep_counter"].update(descend_knee_angle="낮게"))
    with pytest.raises(ConfigError, match="descend_knee_angle"):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("rep_counter", "descend_knee_angle", 170, "descend_knee_angle"),
        ("rep_counter", "min_rep_depth_angle", 160, "min_rep_depth_angle"),
        ("rep_counter", "standing_knee_angle", 190, "standing_knee_angle"),
        ("smoothing", "ema_alpha", 0.0, "ema_alpha"),
        ("smoothing", "ema_alpha", 1.5, "ema_alpha"),
        ("models", "keypoint_min_score", 1.5, "keypoint_min_score"),
        ("models", "min_tracked_keypoints", 18, "min_tracked_keypoints"),
        ("models", "detect_every_n_frames", 0, "detect_every_n_frames"),
        ("server", "port", 0, "port"),
        ("feedback", "keyframe_jpeg_quality", 101, "keyframe_jpeg_quality"),
        ("coach", "timeout_sec", 0, "timeout_sec"),
    ],
)
def test_out_of_range_value_is_reported(tmp_path, section, key, value, message):
    path = write_config(tmp_path, lambda d: d[section].update({key: value}))
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_nested_rule_range_is_reported(tmp_path):
    path = write_config(tmp_path, lambda d: d["rules"]["depth"].update(min_hip_below_knee=1.5))
    with pytest.raises(ConfigError, match="min_hip_below_knee"):
        load_config(path)


def test_invalid_view_is_reported(tmp_path, config):
    path = write_config(tmp_path, lambda d: d["capture"].update(view="top"))
    with pytest.raises(ConfigError):
        load_config(path)
    with pytest.raises(ConfigError):
        config.with_view("top")


def test_with_view(config):
    assert config.with_view("front").capture.view == "front"


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "none.yaml")
