#!/usr/bin/env python3
"""Run one image through the configured inference engine and print JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ml.classes import load_class_catalog
from app.ml.factory import build_inference_engine
from app.services.image import decode_image_bytes


def _prediction_dict(prediction) -> dict[str, object] | None:
    if prediction is None:
        return None
    return {
        "class": prediction.name,
        "category": prediction.category.value,
        "english_name": prediction.english_name,
        "confidence": round(prediction.confidence * 100.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPEG/PNG/WEBP image")
    parser.add_argument("--model-dir", type=Path, help="Override GREENWASTE_MODEL_DIR")
    parser.add_argument("--mock", action="store_true", help="Use the mock engine")
    parser.add_argument("--masks", action="store_true", help="Decode segmentation masks")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    args = parser.parse_args()

    configure_logging("INFO")
    settings = get_settings()
    if args.model_dir:
        settings = settings.model_copy(update={"model_dir": args.model_dir})
    if args.mock:
        settings = settings.model_copy(update={"inference_backend": "mock"})

    if not args.image.exists():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2

    image = decode_image_bytes(args.image.read_bytes(), settings.max_image_dimension)
    catalog = load_class_catalog(settings.resolved_class_config_path)
    engine = build_inference_engine(settings, catalog)
    output = engine.predict(image, return_masks=args.masks)

    payload = {
        "backend": engine.info().backend,
        "detector": engine.info().detector,
        "classifier": engine.info().classifier,
        "image": {"width": output.image_width, "height": output.image_height},
        "latency_ms": round(output.latency_ms, 2),
        "detections": [
            {
                "category": obj.final.category.value,
                "raw_class": obj.final.name,
                "english_name": obj.final.english_name,
                "confidence": round(obj.final.confidence * 100.0, 2),
                "bbox_percent": {
                    "x": round(obj.bbox_percent[0], 2),
                    "y": round(obj.bbox_percent[1], 2),
                    "width": round(obj.bbox_percent[2], 2),
                    "height": round(obj.bbox_percent[3], 2),
                },
                "bbox_xyxy": [round(value, 2) for value in obj.bbox_xyxy],
                "detector": _prediction_dict(obj.detector),
                "classifier": _prediction_dict(obj.classifier),
                "mask_shape": list(obj.mask.shape) if obj.mask is not None else None,
            }
            for obj in output.objects
        ],
    }
    print(json.dumps(payload, indent=2 if args.pretty else None, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
