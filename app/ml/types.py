"""Internal ML data structures shared by detectors, classifiers and services."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.domain import WasteCategory


@dataclass(frozen=True)
class EngineInfo:
    backend: str
    detector: str
    classifier: str | None
    detector_loaded: bool
    classifier_loaded: bool
    detector_input_size: int
    classifier_input_size: int | None


@dataclass(frozen=True)
class ClassPrediction:
    index: int
    name: str
    confidence: float  # 0..1
    category: WasteCategory
    english_name: str


@dataclass
class ObjectPrediction:
    detector: ClassPrediction
    final: ClassPrediction
    bbox_xyxy: tuple[float, float, float, float]
    bbox_percent: tuple[float, float, float, float]
    classifier: ClassPrediction | None = None
    mask: np.ndarray | None = field(default=None, repr=False)


@dataclass
class InferenceOutput:
    objects: list[ObjectPrediction]
    image_width: int
    image_height: int
    latency_ms: float
