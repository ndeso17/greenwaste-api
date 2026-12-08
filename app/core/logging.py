"""Logging setup shared by the API and the offline scripts."""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(handler)
    root.setLevel(level.upper())

    # Keep third-party access logs readable but not noisy.
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    logging.getLogger("multipart").setLevel(logging.WARNING)
