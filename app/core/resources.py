"""Process-level RAM/CPU guardrails configured from environment variables.

The dashboard demo can run comfortably on a laptop, but the backend is also
deployed on small edge boxes. These helpers keep a single process inside a
budget set in ``.env``:

* RAM: ``RLIMIT_AS`` hard cap (``GREENWASTE_MAX_RAM_MB``).
* CPU: ONNX thread counts + thread-pool size + optional cgroup v2 quota
  (``GREENWASTE_MAX_CPU_PERCENT``) + optional core pinning
  (``GREENWASTE_CPU_AFFINITY``).
* Load: in-flight request cap (``GREENWASTE_MAX_CONCURRENCY``) handled by
  ``ConcurrencyLimitMiddleware``.

All limits are opt-in: a value of ``0`` (or empty) leaves the OS defaults.
"""

from __future__ import annotations

import logging
import os
import resource
from pathlib import Path

from app.core.config import Settings

logger = logging.getLogger(__name__)

_MB = 1024 * 1024
_ONNX_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def apply_process_limits(settings: Settings) -> None:
    """Apply every configured guardrail. Safe to call more than once."""
    applied: list[str] = []

    if settings.max_ram_mb > 0 and _limit_address_space(settings.max_ram_mb):
        applied.append(f"ram<={settings.max_ram_mb}MB")

    cores = parse_cpu_affinity(settings.cpu_affinity)
    if cores and _pin_cpu_affinity(cores):
        applied.append(f"cpu-cores={cores}")
    elif settings.max_cpu_percent > 0 and _apply_cpu_quota(settings.max_cpu_percent):
        applied.append(f"cpu<={settings.max_cpu_percent}%")

    if settings.thread_pool_workers > 0 and _limit_thread_pool(settings.thread_pool_workers):
        applied.append(f"threads={settings.thread_pool_workers}")

    if applied:
        logger.info("Resource limits active: %s", ", ".join(applied))
    else:
        logger.info("Resource limits disabled (no GREENWASTE_MAX_* values set)")


def parse_cpu_affinity(raw: str | None) -> list[int] | None:
    """Parse ``"0,1"`` / ``"0 1"`` into a sorted list of unique core ids."""
    if not raw:
        return None
    try:
        cores = sorted({int(part) for part in raw.replace(",", " ").split()})
    except ValueError:
        logger.warning(
            "Invalid GREENWASTE_CPU_AFFINITY=%r; expected core ids like '0,1'", raw
        )
        return None
    return cores or None


def export_thread_env(settings: Settings) -> None:
    """Help native libraries respect the thread budget.

    Some BLAS/OpenMP builds read these once at import time, so they are also
    exported here as a best-effort fallback for ``uvicorn --reload`` sessions.
    """
    workers = max(settings.onnx_intra_op_threads, settings.onnx_inter_op_threads)
    for variable in _ONNX_ENV_VARS:
        os.environ.setdefault(variable, str(workers))


def _limit_address_space(max_ram_mb: int) -> bool:
    wanted = max_ram_mb * _MB
    try:
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            wanted = min(wanted, hard)
        resource.setrlimit(resource.RLIMIT_AS, (wanted, wanted))
        logger.info("RAM limit active: RLIMIT_AS=%s MB", max_ram_mb)
        return True
    except (ValueError, OSError) as exc:
        logger.warning("Could not apply RAM limit of %s MB: %s", max_ram_mb, exc)
        return False


def _pin_cpu_affinity(cores: list[int]) -> bool:
    if not hasattr(os, "sched_setaffinity"):
        logger.warning("CPU affinity is not supported on this platform")
        return False
    try:
        os.sched_setaffinity(0, set(cores))
        effective = sorted(os.sched_getaffinity(0))
        logger.info("CPU affinity pinned to cores %s", effective)
        return True
    except OSError as exc:
        logger.warning("Could not pin CPU affinity to %s: %s", cores, exc)
        return False


def _apply_cpu_quota(percent: int) -> bool:
    """Write a cgroup v2 ``cpu.max`` quota when the process may do so."""
    directory = _current_cgroup_dir()
    if directory is not None:
        period = 100_000  # microseconds, cgroup v2 default
        quota = max(1, int(period * percent / 100))
        target = directory / "cpu.max"
        try:
            previous = target.read_text(encoding="utf-8").strip()
            target.write_text(f"{quota} {period}\n", encoding="utf-8")
        except OSError as exc:
            logger.info(
                "cgroup cpu.max not writable (%s); trying CPU affinity fallback", exc
            )
        else:
            logger.info(
                "CPU quota active: %s%% (cpu.max=%s %s, previous=%r)",
                percent,
                quota,
                period,
                previous,
            )
            return True

    # Fallback: pin to ceil(percent / 100) cores. This is coarse (one core is
    # 100%) but works without a writable cgroup or root privileges.
    fallback_cores = _cores_for_percent(percent)
    if fallback_cores and _pin_cpu_affinity(fallback_cores):
        logger.info(
            "CPU limited to %s core(s) as a fallback for %s%%; use systemd CPUQuota "
            "or a container --cpus limit for sub-core throttling",
            len(fallback_cores),
            percent,
        )
        return True
    return False


def _cores_for_percent(percent: int) -> list[int]:
    total = os.cpu_count() or 1
    wanted = max(1, min(total, -(-percent // 100)))  # ceil(percent / 100)
    try:
        available = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = list(range(total))
    return available[:wanted]


def _current_cgroup_dir() -> Path | None:
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):
                relative = line[3:].strip().lstrip("/")
                return Path("/sys/fs/cgroup") / relative
    except OSError:
        return None
    return None


def _limit_thread_pool(workers: int) -> bool:
    try:
        import anyio.to_thread

        limiter = anyio.to_thread.current_default_thread_limiter()
        limiter.total_tokens = workers
        logger.info("Thread pool limited to %s worker(s)", workers)
        return True
    except Exception:  # pragma: no cover - defensive, anyio API changed rarely
        logger.warning("Could not limit the application thread pool", exc_info=True)
        return False
