"""Guard against stale locks on Genesis's compiled-kernel cache.

Genesis compiles its kernels with Quadrants, which keeps them in an offline cache
(``~/.cache/quadrants/qdcache`` by default, or under ``$XDG_CACHE_HOME``). While a
process reads or writes that cache, Quadrants holds a lock: an empty file such as
``kernel_compilation_manager/qdcache.lock``, created when it takes the lock and
deleted when it releases it. A process killed while holding it (``kill -9``, the
out-of-memory killer, a timeout) leaves the file behind, and nothing ever removes
it: every later process logs ``Lock ... failed`` and skips the cache, so every run
compiles all kernels from scratch (minutes instead of seconds).

The lock is only held for seconds, while a process starts or exits, so a lock file
older than a few minutes is stale. :func:`remove_stale_kernel_cache_locks` deletes
those. ``import unienv_genesis`` calls it unless the environment variable
``UNIENV_GENESIS_KEEP_KERNEL_CACHE_LOCKS`` is set: imported before ``gs.init()``,
the current run uses the cache; imported after, the run still saves its kernels to
the cache at exit, for the next run.
"""

import glob
import logging
import os
import time
from typing import List, Optional

LOGGER = logging.getLogger(__name__)

#: Age (seconds) past which a lock on the kernel cache is considered stale.
STALE_LOCK_AGE_SECONDS = 600.0


def kernel_cache_dir() -> Optional[str]:
    """Directory of Quadrants' offline kernel cache, or None when it cannot be determined."""
    path = os.environ.get("QD_OFFLINE_CACHE_FILE_PATH")
    if path:
        return os.path.expanduser(path)
    try:
        from quadrants._lib import core
        return core.CompileConfig().offline_cache_file_path
    except Exception:  # Quadrants missing or its internals changed
        return None


def remove_stale_kernel_cache_locks(max_age_seconds: float = STALE_LOCK_AGE_SECONDS) -> List[str]:
    """Delete the lock files in the kernel cache older than ``max_age_seconds``.

    Returns the paths removed; logs a warning for each.
    """
    cache_dir = kernel_cache_dir()
    if not cache_dir or not os.path.isdir(cache_dir):
        return []
    removed = []
    now = time.time()
    for lock_path in glob.glob(os.path.join(cache_dir, "*", "*.lock")):
        try:
            age = now - os.path.getmtime(lock_path)
        except OSError:  # released meanwhile
            continue
        if age < max_age_seconds:
            continue
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            continue
        except OSError as e:
            LOGGER.warning("Could not remove the stale kernel cache lock %s: %s", lock_path, e)
            continue
        LOGGER.warning(
            "Removed a stale lock on Genesis's kernel cache (%s, %.0f minutes old). It was left by a process "
            "killed while holding it, and made every run since compile all kernels from scratch.",
            lock_path, age / 60,
        )
        removed.append(lock_path)
    return removed
