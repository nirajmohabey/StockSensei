"""Local, bounded storage for generated analysis files."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from stocksensei import config

logger = logging.getLogger(__name__)
TTL = 24 * 3600
MAX_FILES = 128
MAX_BYTES = 16 * 1024**2
MAX_SINGLE = 1024**2


def fresh(path: Path, ttl=TTL):
    try:
        info = path.stat()
        if path.is_symlink() or not path.is_file() or not 0 < info.st_size <= MAX_SINGLE:
            return False
        if info.st_mtime < time.time() - ttl:
            return False
        os.utime(path, (time.time(), info.st_mtime))
        return True
    except OSError:
        return False


def prune(directory: Path, suffix: str):
    now = time.time()
    entries = []
    for path in directory.glob("*" + suffix):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if path.name.startswith(".building-"):
                if info.st_mtime < now - 120:
                    path.unlink(missing_ok=True)
                continue
            entries.append((info.st_atime, path, info))
        except FileNotFoundError:
            continue
    used = count = removed = 0
    for _, path, info in sorted(entries, reverse=True):
        if info.st_mtime < now - TTL or count >= MAX_FILES or used + info.st_size > MAX_BYTES:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except PermissionError:
                logger.warning("Artifact busy during quota cleanup")
        else:
            count += 1
            used += info.st_size
    if removed:
        logger.info("Artifact cleanup removed=%d files=%d bytes=%d", removed, count, used)


def prune_all():
    for directory, suffix in ((config.CACHE_DIR, ".csv"), (config.FORECASTS_DIR, ".csv"),
                              (config.PLOTS_DIR, ".png"), (config.SIGNALS_DIR, ".json")):
        prune(directory, suffix)


@contextmanager
def publish(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".building-", suffix=path.suffix, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
        if not 0 < staged.stat().st_size <= MAX_SINGLE:
            raise ValueError("Generated file exceeds storage limit")
        staged.replace(path)
        prune(path.parent, path.suffix)
    finally:
        staged.unlink(missing_ok=True)
