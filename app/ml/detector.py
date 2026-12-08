"""YOLOv8 segmentation/detection ONNX runtime wrapper."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.domain import WasteCategory
from app.ml.classes import ClassCatalog, ClassSpec
from app.ml.postprocess import clip_boxes, nms, sigmoid, xywh2xyxy
from app.ml.preprocess import letterbox
from app.ml.types import ClassPrediction, ObjectPrediction

logger = logging.getLogger(__name__)


class OnnxDetector:
    def __init__(
        self,
        model_path: Path,
        catalog: ClassCatalog,
        input_size: int = 640,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 50,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        cpu_mem_arena: bool = True,
    ) -> None:
        import onnxruntime as ort

        if not model_path.exists():
            raise FileNotFoundError(f"Detector model not found: {model_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, intra_op_threads)
        options.inter_op_num_threads = max(1, inter_op_threads)
        options.enable_cpu_mem_arena = cpu_mem_arena
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.model_name = model_path.name
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections

        inputs = self.session.get_inputs()
        self.output_names = [output.name for output in self.session.get_outputs()]
        if not inputs or not self.output_names:
            raise RuntimeError(f"Invalid ONNX detector graph: {model_path}")
        self.input_name = inputs[0].name

        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        self.model_task = metadata.get("task", "detect")
        self.model_names = self._parse_names(metadata.get("names"))

        # YOLOv8 detection output: [1, 4 + num_classes + mask_dim, anchors].
        output_shape = self.session.get_outputs()[0].shape
        self.mask_dim = 0
        if len(self.session.get_outputs()) > 1:
            proto_shape = self.session.get_outputs()[1].shape
            if len(proto_shape) == 4 and isinstance(proto_shape[1], int):
                self.mask_dim = int(proto_shape[1])

        self.num_classes = len(self.model_names)
        if isinstance(output_shape[1], int) and output_shape[1] > 4:
            derived = int(output_shape[1]) - 4 - self.mask_dim
            if derived > 0:
                self.num_classes = derived
        if self.num_classes <= 0:
            self.num_classes = len(catalog)

        self.classes = self._build_classes(catalog, self.num_classes)
        if self.num_classes != len(catalog):
            logger.warning(
                "Detector has %s classes but class catalog has %s entries; mapping by name.",
                self.num_classes,
                len(catalog),
            )

        # Warm up once so the first real request does not pay graph initialization cost.
        dummy = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        self.session.run(self.output_names, {self.input_name: dummy})
        logger.info(
            "Loaded detector %s (task=%s, classes=%s, masks=%s, input=%s)",
            self.model_name,
            self.model_task,
            self.num_classes,
            bool(self.mask_dim),
            input_size,
        )

    @staticmethod
    def _parse_names(raw: Any) -> dict[int, str]:
        if not raw:
            return {}
        try:
            parsed = ast.literal_eval(str(raw))
        except (ValueError, SyntaxError):
            logger.warning("Could not parse detector class metadata: %r", raw)
            return {}

        if isinstance(parsed, dict):
            return {int(key): str(value) for key, value in parsed.items()}
        if isinstance(parsed, (list, tuple)):
            return {index: str(value) for index, value in enumerate(parsed)}
        return {}

    def _build_classes(self, catalog: ClassCatalog, count: int) -> list[ClassSpec]:
        classes: list[ClassSpec] = []
        for index in range(count):
            name = self.model_names.get(index)
            if name is None:
                fallback = catalog.by_index(index)
                if fallback is None:
                    name = f"class_{index}"
                else:
                    classes.append(fallback)
                    continue
            classes.append(catalog.resolve(name, index))
        return classes

    def _spec_for(self, index: int) -> ClassSpec:
        if 0 <= index < len(self.classes):
            return self.classes[index]
        return ClassSpec(
            index=index,
            name=f"class_{index}",
            category=WasteCategory.ORGANIK,
            english_name=f"Class {index}",
        )

    def predict(self, image: Image.Image, return_masks: bool = False) -> list[ObjectPrediction]:
        original_width, original_height = image.size
        tensor, ratio, pad_x, pad_y = letterbox(image, self.input_size)
        outputs = self.session.run(self.output_names, {self.input_name: tensor})

        predictions = np.asarray(outputs[0])
        if predictions.ndim == 3:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise RuntimeError(f"Unexpected detector output shape: {predictions.shape}")
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        num_classes = predictions.shape[1] - 4 - self.mask_dim
        if num_classes <= 0:
            raise RuntimeError(f"Unexpected detector output shape: {predictions.shape}")

        class_scores = predictions[:, 4 : 4 + num_classes]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
        candidate_mask = np.isfinite(scores) & (scores >= self.confidence_threshold)
        candidate_indices = np.flatnonzero(candidate_mask)
        if candidate_indices.size == 0:
            return []

        boxes = xywh2xyxy(predictions[candidate_indices, :4])
        boxes = clip_boxes(boxes, self.input_size, self.input_size)
        scores = scores[candidate_indices]
        class_ids = class_ids[candidate_indices]

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        valid = (widths > 1.0) & (heights > 1.0)
        boxes = boxes[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]
        candidate_indices = candidate_indices[valid]
        if boxes.shape[0] == 0:
            return []

        # YOLO default: per-class NMS.
        kept: list[int] = []
        for class_id in np.unique(class_ids):
            class_positions = np.flatnonzero(class_ids == class_id)
            for local_index in nms(
                boxes[class_positions], scores[class_positions], self.iou_threshold
            ):
                kept.append(int(class_positions[local_index]))

        kept = sorted(kept, key=lambda item: float(scores[item]), reverse=True)
        kept = kept[: self.max_detections]
        if not kept:
            return []

        kept_array = np.asarray(kept, dtype=np.int64)
        boxes_input = boxes[kept_array]
        kept_scores = scores[kept_array]
        kept_class_ids = class_ids[kept_array]
        kept_candidate_indices = candidate_indices[kept_array]

        boxes_original = boxes_input.copy()
        boxes_original[:, [0, 2]] = (boxes_original[:, [0, 2]] - pad_x) / ratio
        boxes_original[:, [1, 3]] = (boxes_original[:, [1, 3]] - pad_y) / ratio
        boxes_original = clip_boxes(boxes_original, original_width, original_height)

        masks = (
            self._decode_masks(
                outputs=outputs,
                predictions=predictions,
                kept_candidate_indices=kept_candidate_indices,
                boxes_input=boxes_input,
                boxes_original=boxes_original,
                num_classes=num_classes,
            )
            if return_masks
            else None
        )

        results: list[ObjectPrediction] = []
        for position, box in enumerate(boxes_original):
            x1, y1, x2, y2 = (float(value) for value in box)
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            class_index = int(kept_class_ids[position])
            spec = self._spec_for(class_index)
            prediction = ClassPrediction(
                index=class_index,
                name=spec.name,
                confidence=float(np.clip(kept_scores[position], 0.0, 1.0)),
                category=spec.category,
                english_name=spec.english_name,
            )
            percent = (
                float(np.clip(x1 / original_width * 100.0, 0.0, 100.0)),
                float(np.clip(y1 / original_height * 100.0, 0.0, 100.0)),
                float(np.clip((x2 - x1) / original_width * 100.0, 0.0, 100.0)),
                float(np.clip((y2 - y1) / original_height * 100.0, 0.0, 100.0)),
            )
            results.append(
                ObjectPrediction(
                    detector=prediction,
                    final=prediction,
                    bbox_xyxy=(x1, y1, x2, y2),
                    bbox_percent=percent,
                    mask=masks[position] if masks is not None else None,
                )
            )
        return results

    def _decode_masks(
        self,
        *,
        outputs: list[Any],
        predictions: np.ndarray,
        kept_candidate_indices: np.ndarray,
        boxes_input: np.ndarray,
        boxes_original: np.ndarray,
        num_classes: int,
    ) -> list[np.ndarray] | None:
        if not self.mask_dim or len(outputs) < 2:
            return None

        protos = np.asarray(outputs[1])
        if protos.ndim == 4:
            protos = protos[0]
        if protos.ndim != 3 or protos.shape[0] != self.mask_dim:
            logger.warning("Unexpected mask prototype shape: %s", protos.shape)
            return None

        coefficients = predictions[
            kept_candidate_indices, 4 + num_classes : 4 + num_classes + self.mask_dim
        ]
        try:
            flat_masks = sigmoid(coefficients @ protos.reshape(self.mask_dim, -1))
        except ValueError:
            logger.exception("Could not decode segmentation masks")
            return None
        mask_height, mask_width = protos.shape[1], protos.shape[2]
        flat_masks = flat_masks.reshape(-1, mask_height, mask_width)

        scale_x = mask_width / self.input_size
        scale_y = mask_height / self.input_size
        decoded: list[np.ndarray] = []
        for position, box in enumerate(boxes_input):
            x1 = max(0, min(mask_width - 1, int(box[0] * scale_x)))
            y1 = max(0, min(mask_height - 1, int(box[1] * scale_y)))
            x2 = max(x1 + 1, min(mask_width, int(np.ceil(box[2] * scale_x))))
            y2 = max(y1 + 1, min(mask_height, int(np.ceil(box[3] * scale_y))))
            crop = flat_masks[position, y1:y2, x1:x2]

            target_width = max(
                1, int(round(boxes_original[position, 2] - boxes_original[position, 0]))
            )
            target_height = max(
                1, int(round(boxes_original[position, 3] - boxes_original[position, 1]))
            )
            resized = Image.fromarray((crop * 255.0).clip(0, 255).astype(np.uint8)).resize(
                (target_width, target_height), Image.Resampling.BILINEAR
            )
            decoded.append(np.asarray(resized) >= 128)
        return decoded
