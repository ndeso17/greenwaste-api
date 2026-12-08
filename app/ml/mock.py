"""Deterministic mock engine for frontend work and tests."""

from __future__ import annotations

import hashlib
import random
import time

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.ml.classes import ClassCatalog
from app.ml.types import ClassPrediction, EngineInfo, InferenceOutput, ObjectPrediction


class MockInferenceEngine:
    def __init__(self, catalog: ClassCatalog, settings: Settings) -> None:
        self.catalog = catalog
        self.settings = settings
        self.detector_input_size = settings.detector_input_size
        self.classifier_input_size = settings.classifier_input_size

    def info(self) -> EngineInfo:
        return EngineInfo(
            backend="mock",
            detector="mock-detector",
            classifier="mock-classifier",
            detector_loaded=True,
            classifier_loaded=True,
            detector_input_size=self.detector_input_size,
            classifier_input_size=self.classifier_input_size,
        )

    def predict(self, image: Image.Image, return_masks: bool = False) -> InferenceOutput:
        started = time.perf_counter()
        digest = hashlib.blake2b(image.tobytes(), digest_size=8).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        width, height = image.size

        count = 1 if min(width, height) < 64 else rng.randint(1, 2)
        specs = self.catalog.specs
        objects: list[ObjectPrediction] = []
        for _ in range(count):
            spec = rng.choice(specs)
            box_width = rng.uniform(0.18, 0.42) * width
            box_height = rng.uniform(0.18, 0.42) * height
            x1 = rng.uniform(0.0, max(0.0, width - box_width))
            y1 = rng.uniform(0.0, max(0.0, height - box_height))
            x2 = min(width, x1 + box_width)
            y2 = min(height, y1 + box_height)

            confidence = rng.uniform(0.86, 0.98)
            detector = ClassPrediction(
                index=spec.index,
                name=spec.name,
                confidence=confidence,
                category=spec.category,
                english_name=spec.english_name,
            )
            classifier = ClassPrediction(
                index=spec.index,
                name=spec.name,
                confidence=min(0.999, confidence + 0.01),
                category=spec.category,
                english_name=spec.english_name,
            )
            percent = (
                x1 / width * 100.0,
                y1 / height * 100.0,
                (x2 - x1) / width * 100.0,
                (y2 - y1) / height * 100.0,
            )
            mask = None
            if return_masks:
                mask = np.zeros((max(1, int(y2 - y1)), max(1, int(x2 - x1))), dtype=bool)
                mask[1:-1, 1:-1] = True
            objects.append(
                ObjectPrediction(
                    detector=detector,
                    final=classifier,
                    bbox_xyxy=(x1, y1, x2, y2),
                    bbox_percent=percent,
                    classifier=classifier,
                    mask=mask,
                )
            )

        return InferenceOutput(
            objects=objects,
            image_width=width,
            image_height=height,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
