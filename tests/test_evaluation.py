from pathlib import Path

import pytest

from deepsquat.analyzer import RepReport
from deepsquat.angles import Measurements
from deepsquat.evaluation import (
    Confusion,
    VideoResult,
    evaluate,
    load_labels,
    render_markdown,
    split_labeled,
    summary_json,
)
from deepsquat.rep_counter import Rep
from deepsquat.rules import evaluate_rep

HEADER = "video,rep,view,depth,torso_lean,knee_valgus\n"


def write_labels(tmp_path, rows):
    (tmp_path / "labels.csv").write_text(HEADER + "".join(rows), encoding="utf-8")
    return load_labels(tmp_path)


def side_rep(config, index, lean):
    rep = Rep(index, 0, 5, 10, 0.0, 1.0, 70.0, Measurements(70.0, 60.0, lean, 0.1, None, "left"), None)
    return RepReport(rep, evaluate_rep(rep, "side", config.rules), None)


def test_confusion_metrics():
    c = Confusion()
    for predicted, actual in [(True, True), (True, False), (False, True), (False, False), (True, True)]:
        c.add(predicted, actual)
    assert (c.tp, c.fp, c.fn, c.tn) == (2, 1, 1, 1)
    assert c.accuracy == pytest.approx(0.6)
    assert c.precision == pytest.approx(2 / 3)
    assert c.recall == pytest.approx(2 / 3)
    assert Confusion().recall is None


def test_load_labels_validates(tmp_path):
    labels = write_labels(tmp_path, ["side_01.mp4,2,side,pass,fail,-\n", "side_01.mp4,1,side,pass,pass,-\n"])
    assert [row.rep for row in labels["side_01.mp4"]] == [1, 2]
    with pytest.raises(ValueError):
        write_labels(tmp_path, ["side_01.mp4,1,side,good,pass,-\n"])


def test_evaluate_scores_checks(config, tmp_path):
    labels = write_labels(tmp_path, ["side_01.mp4,1,side,pass,pass,-\n", "side_01.mp4,2,side,pass,fail,-\n"])
    result = VideoResult("side_01.mp4", "side", [side_rep(config, 1, 20), side_rep(config, 2, 60)], 300, 10.0)
    summary = evaluate([result], labels)
    assert summary.rep_count_accuracy == 1.0
    assert summary.mean_fps == pytest.approx(30.0)
    torso = summary.confusions["torso_lean"]
    assert (torso.tp, torso.tn) == (1, 1)
    assert summary.confusions["knee_valgus"].total == 0
    text = render_markdown(summary)
    assert "100.0%" in text
    assert "side_01.mp4" in text


@pytest.mark.parametrize(
    "rows",
    [
        ["side_01.mp4,1,side,pass,pass,-\n", "side_01.mp4,3,side,pass,pass,-\n"],
        ["side_01.mp4,1,side,pass,pass,-\n", "side_01.mp4,1,side,pass,fail,-\n"],
        ["side_01.mp4,1,side,pass,pass,-\n", "side_01.mp4,2,front,-,-,pass\n"],
    ],
)
def test_load_labels_rejects_gaps_duplicates_and_mixed_views(tmp_path, rows):
    with pytest.raises(ValueError):
        write_labels(tmp_path, rows)


def test_unlabeled_videos_are_skipped(tmp_path):
    labels = write_labels(tmp_path, ["front_01.mp4,1,front,-,-,pass\n"])
    videos = [Path("demo.mp4"), Path("front_01.mp4"), Path("side_09.mp4")]
    labeled, skipped = split_labeled(videos, labels)
    assert labeled == [(Path("front_01.mp4"), "front")]
    assert skipped == [Path("demo.mp4"), Path("side_09.mp4")]


def test_unknown_checks_are_counted_apart(config, tmp_path):
    labels = write_labels(tmp_path, ["side_01.mp4,1,side,pass,fail,-\n", "side_01.mp4,2,side,pass,fail,-\n"])
    result = VideoResult("side_01.mp4", "side", [side_rep(config, 1, None), side_rep(config, 2, 60)], 300, 10.0)
    summary = evaluate([result], labels, ["demo.mp4"])
    torso = summary.confusions["torso_lean"]
    assert (torso.tp, torso.unknown, torso.total) == (1, 1, 1)
    text = render_markdown(summary)
    assert "판정 불가" in text
    assert "demo.mp4" in text
    assert summary_json(summary)["skipped"] == ["demo.mp4"]
