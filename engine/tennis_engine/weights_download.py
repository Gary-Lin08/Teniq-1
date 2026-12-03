"""Quiet, hash-checked downloads of official TorchVision weights into the Torch cache.

Unlike `torch.hub.download_url_to_file`, this reports progress as a fraction of all bytes still
to fetch, so `teniq analyze` can show the downloads on its own "Loading models" bar instead of a
second progress display.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse

import torch

CHUNK = 1 << 20


def cache_path(url: str) -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name


def _size(url: str) -> int:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            return int(response.headers.get("Content-Length") or 0)
    except (OSError, ValueError):
        return 0


def ensure_weights(urls: Sequence[str], report: Callable[[float], None] | None = None) -> list[Path]:
    """Download each file missing from the cache and return the cached paths.

    Each file is checked against the SHA-256 prefix in its name (`name-<hash>.pth`) before it is
    moved into place. `report` receives the fraction of all missing bytes fetched so far.
    """
    paths = [cache_path(url) for url in urls]
    missing = [(url, path) for url, path in zip(urls, paths) if not path.is_file()]
    if not missing:
        return paths
    sizes = [_size(url) for url, _ in missing]
    total = sum(sizes) if all(sizes) else 0
    done = 0
    if report is not None and total:
        report(0.0)  # Marks the start of the transfer, so time left reflects download speed.
    for url, path in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        fd, partial = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".partial")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as response:
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if report is not None and total:
                        report(min(done / total, 1.0))
            expected = path.stem.rsplit("-", 1)[-1]
            if not digest.hexdigest().startswith(expected):
                raise RuntimeError(f"Downloaded {path.name} does not match its hash prefix {expected}")
            os.replace(partial, path)
        finally:
            Path(partial).unlink(missing_ok=True)
    return paths
