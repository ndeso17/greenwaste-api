"""Domain-level exceptions and their HTTP mapping."""

from __future__ import annotations


class AppError(Exception):
    status_code = 500
    code = "internal_error"
    default_message = "Internal server error"

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)


class ImageValidationError(AppError):
    status_code = 400
    code = "invalid_image"
    default_message = "The uploaded file is not a valid image"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"
    default_message = "Unsupported image content type"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"
    default_message = "Uploaded image is too large"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"
    default_message = "Resource not found"


class ModelNotReadyError(AppError):
    status_code = 503
    code = "model_not_ready"
    default_message = "Inference model is not ready"


class UnauthorizedError(AppError):
    status_code = 401
    code = "unauthorized"
    default_message = "Invalid or missing admin key"
