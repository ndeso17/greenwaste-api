"""Two-stage inference: detector → optional classifier refinement."""

from __future__ import annotations

import logging
import time

from PIL import Image

from app.core.config import Settings
from app.ml.classifier import OnnxClassifier
from app.ml.detector import OnnxDetector
from app.ml.types import EngineInfo, InferenceOutput

logger = logging.getLogger(__name__)


class InferencePipeline:
    def __init__(
        self,
        detector: OnnxDetector,
        classifier: OnnxClassifier | None,
        settings: Settings,
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.classifier_confidence_threshold = settings.classifier_confidence_threshold

    def info(self) -> EngineInfo:
        return EngineInfo(
            backend="onnx",
            detector=self.detector.model_name,
            classifier=self.classifier.model_name if self.classifier else None,
            detector_loaded=True,
            classifier_loaded=self.classifier is not None,
            detector_input_size=self.detector.input_size,
            classifier_input_size=self.classifier.input_size if self.classifier else None,
        )

    def predict(self, image: Image.Image, return_masks: bool = False) -> InferenceOutput:
        started = time.perf_counter()
        objects = self.detector.predict(image, return_masks=return_masks)

        if self.classifier is not None and objects:
            predictions = self.classifier.classify(image, [obj.bbox_xyxy for obj in objects])
            for obj, prediction in zip(objects, predictions, strict=True):
                if prediction is None:
                    continue
                obj.classifier = prediction
                # Only let the classifier refine the detector when it is both
                # reasonably confident and at least as confident as the detector.
                if (
                    prediction.confidence >= self.classifier_confidence_threshold
                    and prediction.confidence >= obj.detector.confidence
                ):
                    obj.final = prediction

        return InferenceOutput(
            objects=objects,
            image_width=image.width,
            image_height=image.height,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
