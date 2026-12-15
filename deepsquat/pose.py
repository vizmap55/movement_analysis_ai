from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from deepsquat.config import ModelConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseResult:
    keypoints: np.ndarray
    scores: np.ndarray
    box: np.ndarray


class PoseModel(Protocol):
    def detect_people(self, rgb: np.ndarray) -> np.ndarray: ...

    def estimate(self, rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class PoseEstimator:
    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
        from transformers.models.vitpose.image_processing_vitpose import box_to_center_and_scale, get_warp_matrix

        self._torch = torch
        self._box_to_center_and_scale = box_to_center_and_scale
        self._get_warp_matrix = get_warp_matrix
        self._threshold = config.detector_threshold
        device = config.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA GPU를 찾지 못해 CPU로 실행합니다. 속도가 많이 느릴 수 있습니다.")
            device = "cpu"
        self.device = torch.device(device)
        self._pose_dtype = torch.float16 if config.pose_fp16 and self.device.type == "cuda" else torch.float32
        torch.backends.cudnn.benchmark = True

        self._det_processor = AutoProcessor.from_pretrained(config.detector)
        self._detector = RTDetrForObjectDetection.from_pretrained(config.detector).to(self.device).eval()
        labels = {name.lower(): idx for idx, name in self._detector.config.id2label.items()}
        self._person_label = labels["person"]

        self._pose_processor = AutoProcessor.from_pretrained(config.pose)
        self._pose_model = (
            VitPoseForPoseEstimation.from_pretrained(config.pose, dtype=self._pose_dtype).to(self.device).eval()
        )
        size = self._pose_processor.size
        self._input_size = (int(size["width"]), int(size["height"]))
        self._normalize_factor = float(self._pose_processor.normalize_factor)
        self._mean = torch.tensor(self._pose_processor.image_mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(self._pose_processor.image_std, device=self.device).view(1, 3, 1, 1)
        self._warm_up()

    def _warm_up(self) -> None:
        width, height = self._input_size
        dummy = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
        self.detect_people(dummy)
        self.estimate(dummy, np.array([0, 0, width, height], dtype=np.float32))

    def detect_people(self, rgb: np.ndarray) -> np.ndarray:
        torch = self._torch
        height, width = rgb.shape[:2]
        inputs = self._det_processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self._detector(**inputs)
        result = self._det_processor.post_process_object_detection(
            outputs, threshold=self._threshold, target_sizes=[(height, width)]
        )[0]
        boxes = result["boxes"][result["labels"] == self._person_label]
        return boxes.float().cpu().numpy()

    def estimate(self, rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        x1, y1, x2, y2 = (float(v) for v in box)
        coco_box = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
        width, height = self._input_size
        center, scale = self._box_to_center_and_scale(coco_box, image_width=width, image_height=height)
        matrix = self._get_warp_matrix(0, center * 2.0, np.array((width, height)) - 1.0, scale * self._normalize_factor)
        crop = cv2.warpAffine(rgb, matrix, (width, height), flags=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        pixel_values = ((tensor - self._mean) / self._std).to(self._pose_dtype)
        with torch.inference_mode():
            outputs = self._pose_model(pixel_values=pixel_values)
        outputs.heatmaps = outputs.heatmaps.float()
        person = self._pose_processor.post_process_pose_estimation(outputs, boxes=[[coco_box]])[0][0]
        return person["keypoints"].numpy().astype(np.float32), person["scores"].numpy().astype(np.float32)


def box_area(box: np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.array([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    overlap = box_area(inter)
    union = box_area(a) + box_area(b) - overlap
    return overlap / union if union > 0.0 else 0.0


class PersonTracker:
    def __init__(self, model: PoseModel, config: ModelConfig) -> None:
        self._model = model
        self._every = config.detect_every_n_frames
        self._padding = config.track_box_padding
        self._min_score = config.keypoint_min_score
        self._min_keypoints = config.min_tracked_keypoints
        self._box: np.ndarray | None = None
        self._frames_since_detect = 0

    def reset(self) -> None:
        self._box = None
        self._frames_since_detect = 0

    def _pick(self, boxes: np.ndarray) -> np.ndarray:
        if self._box is not None:
            overlaps = [box_iou(self._box, b) for b in boxes]
            best = int(np.argmax(overlaps))
            if overlaps[best] > 0.0:
                return boxes[best]
        return boxes[int(np.argmax([box_area(b) for b in boxes]))]

    def _box_from_keypoints(self, points: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
        height, width = frame_shape[:2]
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        pad_x = (x2 - x1) * self._padding
        pad_y = (y2 - y1) * self._padding
        return np.array(
            [max(0.0, x1 - pad_x), max(0.0, y1 - pad_y), min(width - 1.0, x2 + pad_x), min(height - 1.0, y2 + pad_y)],
            dtype=np.float32,
        )

    def update(self, rgb: np.ndarray) -> PoseResult | None:
        if self._box is None or self._frames_since_detect >= self._every:
            boxes = self._model.detect_people(rgb)
            self._frames_since_detect = 0
            if len(boxes) == 0:
                self._box = None
                return None
            self._box = np.asarray(self._pick(boxes), dtype=np.float32)
        self._frames_since_detect += 1
        box = self._box
        keypoints, scores = self._model.estimate(rgb, box)
        valid = scores >= self._min_score
        if int(valid.sum()) < self._min_keypoints:
            self._box = None
            return None
        self._box = self._box_from_keypoints(keypoints[valid], rgb.shape)
        return PoseResult(keypoints, scores, box)
