"""Portable runtime helpers (CPU thread count)."""

import os


def claimed() -> int:
    """Number of CPU cores this process may use.

    Respects ``$SP_THREADS`` when set; on Linux uses ``os.sched_getaffinity(0)``,
    falling back to ``os.cpu_count()`` on macOS and other platforms.
    """
    env = os.environ.get("SP_THREADS")
    if env:
        return int(env)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
