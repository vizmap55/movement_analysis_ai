from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

from deepsquat.analyzer import RepReport, SquatAnalyzer
from deepsquat.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config, validate_view
from deepsquat.drawing import resize_to_width
from deepsquat.pose import PoseModel
from deepsquat.rules import DEPTH, FAIL, KNEE_VALGUS, PASS, TITLES, TORSO_LEAN, UNKNOWN

CHECK_KEYS = (DEPTH, TORSO_LEAN, KNEE_VALGUS)
SKIP = "-"
LABEL_COLUMNS = ("video", "rep", "view", *CHECK_KEYS)
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".webm", ".mkv")
PERCENT = 100


@dataclass(frozen=True)
class LabelRow:
    video: str
    rep: int
    view: str
    checks: dict[str, str]


@dataclass
class VideoResult:
    video: str
    view: str
    reps: list[RepReport]
    frames: int
    seconds: float

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    unknown: int = 0

    def add(self, predicted_fail: bool, actual_fail: bool) -> None:
        if predicted_fail and actual_fail:
            self.tp += 1
        elif predicted_fail:
            self.fp += 1
        elif actual_fail:
            self.fn += 1
        else:
            self.tn += 1

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float | None:
        return (self.tp + self.tn) / self.total if self.total else None

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


@dataclass(frozen=True)
class VideoSummary:
    video: str
    view: str
    expected_reps: int
    counted_reps: int
    fps: float

    @property
    def matched(self) -> bool:
        return self.expected_reps == self.counted_reps


@dataclass
class EvaluationSummary:
    videos: list[VideoSummary]
    confusions: dict[str, Confusion] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    @property
    def rep_count_accuracy(self) -> float | None:
        if not self.videos:
            return None
        return sum(v.matched for v in self.videos) / len(self.videos)

    @property
    def mean_fps(self) -> float | None:
        if not self.videos:
            return None
        return sum(v.fps for v in self.videos) / len(self.videos)


def load_labels(folder: Path) -> dict[str, list[LabelRow]]:
    labels: dict[str, list[LabelRow]] = {}
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = [c for c in LABEL_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{path.name}에 필요한 열이 없습니다: {', '.join(missing)}")
            for line in reader:
                validate_view(line["view"].strip())
                checks = {key: line[key].strip().lower() for key in CHECK_KEYS}
                for key, value in checks.items():
                    if value not in (PASS, FAIL, SKIP):
                        raise ValueError(f"{path.name}: {key} 값은 pass, fail, - 중 하나여야 합니다: {value!r}")
                row = LabelRow(line["video"].strip(), int(line["rep"]), line["view"].strip(), checks)
                labels.setdefault(row.video, []).append(row)
    for video, rows in labels.items():
        rows.sort(key=lambda r: r.rep)
        if [row.rep for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"{video}의 rep 번호는 1부터 빠짐없이 한 번씩 이어져야 합니다.")
        views = sorted({row.view for row in rows})
        if len(views) > 1:
            raise ValueError(f"{video}의 라벨에 촬영 방향이 섞여 있습니다: {', '.join(views)}")
    return labels


def split_labeled(videos: list[Path], labels: dict[str, list[LabelRow]]) -> tuple[list[tuple[Path, str]], list[Path]]:
    labeled = [(video, labels[video.name][0].view) for video in videos if video.name in labels]
    skipped = [video for video in videos if video.name not in labels]
    return labeled, skipped


def analyze_video(path: Path, view: str, config: Config, model: PoseModel) -> VideoResult:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"영상의 FPS를 알 수 없습니다: {path}")
    analyzer = SquatAnalyzer(config, model, view)
    reps: list[RepReport] = []
    frames = 0
    started = time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = resize_to_width(frame, config.capture.frame_width)
        result = analyzer.process(frame, frames / fps)
        frames += 1
        if result.rep is not None:
            reps.append(result.rep)
    capture.release()
    return VideoResult(path.name, view, reps, frames, time.perf_counter() - started)


def evaluate(
    results: list[VideoResult], labels: dict[str, list[LabelRow]], skipped: list[str] | None = None
) -> EvaluationSummary:
    summary = EvaluationSummary(
        videos=[], confusions={key: Confusion() for key in CHECK_KEYS}, skipped=list(skipped or [])
    )
    for result in results:
        rows = labels.get(result.video, [])
        summary.videos.append(VideoSummary(result.video, result.view, len(rows), len(result.reps), result.fps))
        for row, rep in zip(rows, result.reps, strict=False):
            predicted = {check.key: check for check in rep.checks}
            for key in CHECK_KEYS:
                actual = row.checks[key]
                if actual == SKIP or key not in predicted:
                    continue
                if predicted[key].verdict == UNKNOWN:
                    summary.confusions[key].unknown += 1
                else:
                    summary.confusions[key].add(predicted[key].failed, actual == FAIL)
    return summary


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * PERCENT:.1f}%"


def render_markdown(summary: EvaluationSummary) -> str:
    matched = sum(v.matched for v in summary.videos)
    speed = "-" if summary.mean_fps is None else f"{summary.mean_fps:.1f} FPS"
    lines = [
        "# DeepSquat 평가 결과",
        "",
        f"- 반복 카운트 정확도: {_pct(summary.rep_count_accuracy)} ({matched}/{len(summary.videos)} 영상)",
        f"- 평균 처리 속도: {speed}",
        "",
        "## 영상별 반복 횟수",
        "",
        "| 영상 | 방향 | 정답 | 측정 | 일치 | FPS |",
        "|---|---|---|---|---|---|",
    ]
    for v in summary.videos:
        mark = "O" if v.matched else "X"
        lines.append(f"| {v.video} | {v.view} | {v.expected_reps} | {v.counted_reps} | {mark} | {v.fps:.1f} |")
    lines += [
        "",
        "## 항목별 판정 (양성 = 틀린 자세)",
        "",
        "| 항목 | 표본 | 정확도 | 정밀도 | 재현율 | TP | FP | FN | TN | 판정 불가 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, c in summary.confusions.items():
        lines.append(
            f"| {TITLES[key]} | {c.total} | {_pct(c.accuracy)} | {_pct(c.precision)} | {_pct(c.recall)} "
            f"| {c.tp} | {c.fp} | {c.fn} | {c.tn} | {c.unknown} |"
        )
    lines += [
        "",
        "반복 횟수가 정답과 다른 영상은 앞에서부터 같은 순서의 반복끼리 비교했습니다.",
        "관절이 보이지 않아 판정하지 못한 반복은 정확도 계산에서 빼고 '판정 불가'로 따로 셌습니다.",
    ]
    if summary.skipped:
        lines.append(f"라벨이 없어 평가하지 않은 영상: {', '.join(summary.skipped)}")
    return "\n".join(lines) + "\n"


def summary_json(summary: EvaluationSummary) -> dict:
    return {
        "rep_count_accuracy": summary.rep_count_accuracy,
        "mean_fps": summary.mean_fps,
        "skipped": summary.skipped,
        "videos": [asdict(v) | {"matched": v.matched} for v in summary.videos],
        "checks": {
            key: asdict(c) | {"accuracy": c.accuracy, "precision": c.precision, "recall": c.recall}
            for key, c in summary.confusions.items()
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m deepsquat.evaluation",
        description="녹화 영상을 분석해 정답 라벨과 비교합니다.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="설정 파일 경로")
    parser.add_argument("--videos", default=str(PROJECT_ROOT / "data" / "raw"), help="평가할 영상 폴더")
    parser.add_argument("--labels", default=str(PROJECT_ROOT / "data" / "labels"), help="정답 라벨(CSV) 폴더")
    parser.add_argument("--out", help="결과를 저장할 폴더 (기본값은 outputs/eval)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    config = load_config(args.config)
    labels = load_labels(Path(args.labels))
    videos = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    labeled, skipped = split_labeled(videos, labels)
    for video in skipped:
        print(f"라벨이 없어 건너뜀: {video.name}", flush=True)
    for name in sorted(set(labels) - {video.name for video in videos}):
        print(f"영상이 없어 건너뜀: {name}", flush=True)
    if not labeled:
        raise SystemExit(f"라벨이 있는 영상이 없습니다. 영상은 {args.videos}에, 라벨은 {args.labels}에 두세요.")

    from deepsquat.pose import PoseEstimator

    model = PoseEstimator(config.models)
    results = []
    for video, view in labeled:
        print(f"분석 중: {video.name} ({view})", flush=True)
        results.append(analyze_video(video, view, config, model))

    summary = evaluate(results, labels, [video.name for video in skipped])
    report = render_markdown(summary)
    out = Path(args.out) if args.out else config.output_path() / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(summary_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print(f"저장 위치: {out}")


if __name__ == "__main__":
    main()
