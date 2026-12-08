"""Factory that picks the ONNX pipeline or the mock engine."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.core.errors import ModelNotReadyError
from app.ml.classes import ClassCatalog
from app.ml.classifier import OnnxClassifier
from app.ml.detector import OnnxDetector
from app.ml.mock import MockInferenceEngine
from app.ml.pipeline import InferencePipeline
from app.ml.types import EngineInfo

logger = logging.getLogger(__name__)

InferenceEngine = InferencePipeline | MockInferenceEngine


def build_inference_engine(settings: Settings, catalog: ClassCatalog) -> InferenceEngine:
    if settings.inference_backend == "mock":
        logger.info("Inference backend forced to mock")
        return MockInferenceEngine(catalog, settings)

    detector_path = settings.detector_model_path if settings.detector_enabled else None
    classifier_path = settings.classifier_model_path if settings.classifier_enabled else None

    if settings.inference_backend == "onnx":
        return _build_onnx(settings, catalog, detector_path, classifier_path, strict=True)

    # auto: use ONNX when available, but never prevent the frontend from working.
    if detector_path is None:
        logger.warning("Detector disabled; falling back to mock inference")
        return MockInferenceEngine(catalog, settings)
    if not detector_path.exists():
        logger.warning("Detector model missing at %s; falling back to mock", detector_path)
        return MockInferenceEngine(catalog, settings)

    try:
        return _build_onnx(settings, catalog, detector_path, classifier_path, strict=False)
    except Exception:
        logger.exception("Could not load ONNX models; falling back to mock inference")
        return MockInferenceEngine(catalog, settings)


def _build_onnx(
    settings: Settings,
    catalog: ClassCatalog,
    detector_path,
    classifier_path,
    *,
    strict: bool,
) -> InferencePipeline:
    if detector_path is None or not detector_path.exists():
        raise ModelNotReadyError(f"Detector model not found: {detector_path}")

    detector = OnnxDetector(
        model_path=detector_path,
        catalog=catalog,
        input_size=settings.detector_input_size,
        confidence_threshold=settings.detector_confidence_threshold,
        iou_threshold=settings.detector_iou_threshold,
        max_detections=settings.detector_max_detections,
        intra_op_threads=settings.onnx_intra_op_threads,
        inter_op_threads=settings.onnx_inter_op_threads,
        cpu_mem_arena=settings.onnx_cpu_mem_arena,
    )

    classifier = None
    if classifier_path is not None:
        if classifier_path.exists():
            classifier = OnnxClassifier(
                model_path=classifier_path,
                catalog=catalog,
                input_size=settings.classifier_input_size,
                intra_op_threads=settings.onnx_intra_op_threads,
                inter_op_threads=settings.onnx_inter_op_threads,
                cpu_mem_arena=settings.onnx_cpu_mem_arena,
            )
        elif strict:
            raise ModelNotReadyError(f"Classifier model not found: {classifier_path}")
        else:
            logger.warning("Classifier model missing at %s; detector-only mode", classifier_path)

    return InferencePipeline(detector=detector, classifier=classifier, settings=settings)


def engine_info(engine: InferenceEngine) -> EngineInfo:
    return engine.info()
