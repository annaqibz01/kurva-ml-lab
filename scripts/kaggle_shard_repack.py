"""Helper to repack Kaggle-extracted shard directories into WebDataset .tar archives."""

from __future__ import annotations

import os
import tarfile
from pathlib import Path


def repack_shard_dir(shard_dir: Path, cache_dir: Path) -> Path:
    """Repack a flat extracted shard-XXXXXX directory into a .tar archive atomically."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{shard_dir.name}.tar"
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = cache_dir / f".{shard_dir.name}.tar.tmp"
    files = sorted((f for f in shard_dir.iterdir() if f.is_file()), key=lambda p: p.name)
    with tarfile.open(tmp, mode="w") as tar:
        for file_path in files:
            tar.add(file_path, arcname=file_path.name)
    os.replace(tmp, target)
    return target
