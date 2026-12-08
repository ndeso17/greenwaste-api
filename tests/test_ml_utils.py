"""Unit tests for preprocessing/post-processing and class mapping."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.core.config import REPO_ROOT, Settings
from app.domain import WasteCategory
from app.ml.classes import load_class_catalog
from app.ml.pipeline import InferencePipeline
from app.ml.postprocess import nms, xywh2xyxy
from app.ml.preprocess import classifier_batch, letterbox
from app.ml.types import ClassPrediction, ObjectPrediction


def test_xywh2xyxy():
    boxes = np.array([[10.0, 20.0, 4.0, 6.0]], dtype=np.float32)
    assert xywh2xyxy(boxes).tolist() == [[8.0, 17.0, 12.0, 23.0]]


def test_nms_keeps_highest_score():
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [50.0, 50.0, 60.0, 60.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    kept = nms(boxes, scores, iou_threshold=0.5)
    assert kept == [0, 2]


def test_letterbox_shapes_and_padding():
    image = Image.new("RGB", (640, 320), color=(255, 0, 0))
    tensor, ratio, pad_x, pad_y = letterbox(image, 640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert ratio == 1.0
    assert pad_x == 0
    assert pad_y == 160


def test_classifier_batch_skips_invalid_boxes():
    image = Image.new("RGB", (100, 100), color=(255, 255, 255))
    batch, valid = classifier_batch(image, [(0, 0, 50, 50), (50, 50, 50, 50)], 224)
    assert batch.shape == (1, 3, 224, 224)
    assert valid == [0]


class _FakeDetector:
    model_name = "fake-detector"
    input_size = 640

    def __init__(self, confidence: float) -> None:
        self.confidence = confidence

    def predict(self, image, return_masks=False):
        prediction = ClassPrediction(
            index=1,
            name="kaca",
            confidence=self.confidence,
            category=WasteCategory.KACA,
            english_name="Glass",
        )
        return [
            ObjectPrediction(
                detector=prediction,
                final=prediction,
                bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                bbox_percent=(1.0, 1.0, 20.0, 20.0),
            )
        ]


class _FakeClassifier:
    model_name = "fake-classifier"
    input_size = 224

    def __init__(self, confidence: float) -> None:
        self.confidence = confidence

    def classify(self, image, boxes):
        return [
            ClassPrediction(
                index=6,
                name="plastik",
                confidence=self.confidence,
                category=WasteCategory.PLASTIK,
                english_name="Plastic",
            )
            for _ in boxes
        ]


def _pipeline(detector_confidence: float, classifier_confidence: float):
    settings = Settings(
        inference_backend="mock",
        classifier_confidence_threshold=0.40,
    )
    return InferencePipeline(
        detector=_FakeDetector(detector_confidence),
        classifier=_FakeClassifier(classifier_confidence),
        settings=settings,
    )


def test_pipeline_lets_confident_classifier_refine_detector():
    output = _pipeline(0.60, 0.80).predict(Image.new("RGB", (64, 64)))
    assert output.objects[0].final.name == "plastik"
    assert output.objects[0].detector.name == "kaca"


def test_pipeline_keeps_more_confident_detector():
    output = _pipeline(0.90, 0.55).predict(Image.new("RGB", (64, 64)))
    assert output.objects[0].final.name == "kaca"
    assert output.objects[0].classifier is not None
    assert output.objects[0].classifier.name == "plastik"


def test_class_catalog_maps_green_to_organik():
    catalog = load_class_catalog(REPO_ROOT / "config" / "classes.json")
    assert len(catalog) == 7
    green = catalog.by_name("green")
    assert green is not None
    assert green.category is WasteCategory.ORGANIK
    plastic = catalog.by_name("plastik")
    assert plastic is not None
    assert plastic.category is WasteCategory.PLASTIK
    assert [spec.name for spec in catalog.classifier_specs] == [
        "green",
        "kaca",
        "kardus",
        "kertas",
        "logam",
        "organik",
        "plastik",
    ]
