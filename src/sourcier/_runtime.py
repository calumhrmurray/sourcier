"""Portable runtime helpers (CPU thread count and resilient Numba caching)."""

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


def njit(*args, **kwargs):
    """``numba.njit`` with disk caching enabled when a writable cache locator exists."""
    from numba import njit as _numba_njit

    use_cache = kwargs.pop("cache", True)

    def decorator(fn):
        if use_cache:
            try:
                return _numba_njit(*args, cache=True, **kwargs)(fn)
            except RuntimeError as exc:
                if "no locator available" not in str(exc):
                    raise
        return _numba_njit(*args, cache=False, **kwargs)(fn)

    if len(args) == 1 and callable(args[0]) and not kwargs:
        fn = args[0]
        args = ()
        return decorator(fn)
    return decorator
