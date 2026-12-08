"""ResNet18 ONNX classification wrapper."""

from __future__ import annotations

import ast
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.domain import WasteCategory
from app.ml.classes import ClassCatalog, ClassSpec
from app.ml.preprocess import classifier_batch
from app.ml.types import ClassPrediction

logger = logging.getLogger(__name__)


class OnnxClassifier:
    def __init__(
        self,
        model_path: Path,
        catalog: ClassCatalog,
        input_size: int = 224,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        cpu_mem_arena: bool = True,
    ) -> None:
        import onnxruntime as ort

        if not model_path.exists():
            raise FileNotFoundError(f"Classifier model not found: {model_path}")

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

        inputs = self.session.get_inputs()
        self.output_names = [output.name for output in self.session.get_outputs()]
        if not inputs or not self.output_names:
            raise RuntimeError(f"Invalid ONNX classifier graph: {model_path}")
        self.input_name = inputs[0].name

        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        names = self._parse_names(metadata.get("names"))
        output_shape = self.session.get_outputs()[0].shape
        num_classes = len(catalog)
        if len(output_shape) == 2 and isinstance(output_shape[1], int):
            num_classes = int(output_shape[1])

        classifier_specs = catalog.classifier_specs
        self.classes: list[ClassSpec] = []
        for index in range(num_classes):
            name = names.get(index)
            if name is not None:
                self.classes.append(catalog.resolve(name, index))
            elif 0 <= index < len(classifier_specs):
                self.classes.append(classifier_specs[index])
            else:
                self.classes.append(
                    ClassSpec(
                        index=index,
                        name=f"class_{index}",
                        category=WasteCategory.ORGANIK,
                        english_name=f"Class {index}",
                    )
                )

        dummy = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        self.session.run(self.output_names, {self.input_name: dummy})
        logger.info(
            "Loaded classifier %s (classes=%s, input=%s)",
            self.model_name,
            num_classes,
            input_size,
        )

    @staticmethod
    def _parse_names(raw: Any) -> dict[int, str]:
        if not raw:
            return {}
        try:
            parsed = ast.literal_eval(str(raw))
        except (ValueError, SyntaxError):
            return {}
        if isinstance(parsed, dict):
            return {int(key): str(value) for key, value in parsed.items()}
        if isinstance(parsed, (list, tuple)):
            return {index: str(value) for index, value in enumerate(parsed)}
        return {}

    def classify(
        self, image: Image.Image, boxes: Sequence[tuple[float, float, float, float]]
    ) -> list[ClassPrediction | None]:
        results: list[ClassPrediction | None] = [None] * len(boxes)
        batch, valid_indices = classifier_batch(image, boxes, self.input_size)
        if not valid_indices:
            return results

        outputs = self.session.run(self.output_names, {self.input_name: batch})
        logits = np.asarray(outputs[0])
        if logits.ndim != 2 or logits.shape[0] != len(valid_indices):
            logger.warning("Unexpected classifier output shape: %s", logits.shape)
            return results

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)

        for row, original_index in enumerate(valid_indices):
            class_index = int(np.argmax(probabilities[row]))
            spec = (
                self.classes[class_index]
                if 0 <= class_index < len(self.classes)
                else ClassSpec(
                    index=class_index,
                    name=f"class_{class_index}",
                    category=WasteCategory.ORGANIK,
                    english_name=f"Class {class_index}",
                )
            )
            results[original_index] = ClassPrediction(
                index=class_index,
                name=spec.name,
                confidence=float(np.clip(probabilities[row, class_index], 0.0, 1.0)),
                category=spec.category,
                english_name=spec.english_name,
            )
        return results
