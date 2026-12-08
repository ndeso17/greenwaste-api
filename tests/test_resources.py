"""Resource guardrail settings and helpers."""

from __future__ import annotations

from app.core.config import Settings
from app.core.resources import apply_process_limits, parse_cpu_affinity


def test_resource_limits_default_to_disabled():
    settings = Settings(environment="test")

    assert settings.max_ram_mb == 0
    assert settings.max_cpu_percent == 0
    assert settings.cpu_affinity is None
    assert settings.max_concurrency == 0
    assert settings.thread_pool_workers == 0


def test_resource_limits_are_configurable():
    settings = Settings(
        environment="test",
        max_ram_mb=512,
        max_cpu_percent=150,
        cpu_affinity="0, 1",
        max_concurrency=4,
        thread_pool_workers=2,
        onnx_intra_op_threads=1,
        onnx_inter_op_threads=1,
        onnx_cpu_mem_arena=False,
    )

    assert settings.max_ram_mb == 512
    assert settings.max_cpu_percent == 150
    assert settings.cpu_affinity == "0, 1"
    assert settings.max_concurrency == 4
    assert settings.onnx_cpu_mem_arena is False


def test_cpu_affinity_parsing():
    assert parse_cpu_affinity(None) is None
    assert parse_cpu_affinity("") is None
    assert parse_cpu_affinity("0,1") == [0, 1]
    assert parse_cpu_affinity("2 0 2") == [0, 2]
    assert parse_cpu_affinity("cpu0") is None


def test_apply_process_limits_with_defaults_is_noop():
    # All limits disabled: must not touch RLIMIT/affinity or raise.
    apply_process_limits(Settings(environment="test"))


def test_concurrency_middleware_is_added_when_configured():
    from app.main import create_app

    app = create_app(
        Settings(
            environment="test",
            inference_backend="mock",
            simulation_enabled=False,
            max_concurrency=2,
        )
    )
    names = [middleware.cls.__name__ for middleware in app.user_middleware]
    assert "ConcurrencyLimitMiddleware" in names


def test_concurrency_middleware_is_skipped_by_default():
    from app.main import create_app

    app = create_app(
        Settings(environment="test", inference_backend="mock", simulation_enabled=False)
    )
    names = [middleware.cls.__name__ for middleware in app.user_middleware]
    assert "ConcurrencyLimitMiddleware" not in names
