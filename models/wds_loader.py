"""Bounded-RAM streaming WebDataset DataLoader for Kurva perception training."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader
from webdataset.tariterators import group_by_keys, tar_file_expander

from data_engine.shard_builder import unpack_field_tensor_zstd

DEFAULT_SHUFFLE_BUFFER = 128
MAX_DATALOADER_WORKERS = 1
DEFAULT_PREFETCH_FACTOR = 2


def decode_wds_sample(sample: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decode one WebDataset sample dict into (clean_srgb uint8, gt_tensor float16)."""
    img = np.asarray(Image.open(io.BytesIO(sample["png"])).convert("RGB"), dtype=np.uint8)
    h, w, _ = img.shape
    gt = unpack_field_tensor_zstd(sample["gt.zst"], height=h, width=w)
    return img, gt


def collate_wds_samples(
    batch: list[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Keep (img, gt) sample tuples intact for GPU degradation batching."""
    return batch


def open_local_shards(src: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Open local .wds/.tar shard paths directly without URL scheme parsing."""
    for sample in src:
        url = sample["url"]
        with open(url, "rb") as stream:
            yield {"url": url, "stream": stream}


class RankModuloFilter:
    """Deterministic per-sample rank filter when shard count < world_size."""

    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = max(1, world_size)
        self._idx = 0

    def __call__(self, _sample: dict[str, Any]) -> bool:
        keep = (self._idx % self.world_size) == self.rank
        self._idx += 1
        return keep


def build_wds_dataloader(
    shard_paths: list[Path],
    batch_size: int,
    *,
    num_workers: int = MAX_DATALOADER_WORKERS,
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER,
    prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
    pin_memory: bool = True,
    persistent_workers: bool = False,
    repeat: bool = True,
    rank: int = 0,
    world_size: int = 1,
    split_samples: bool = False,
) -> DataLoader:
    """Create a bounded-memory streaming DataLoader over .wds/.tar shards."""
    if not shard_paths:
        raise ValueError("shard_paths must be non-empty")

    effective_workers = min(max(0, int(num_workers)), MAX_DATALOADER_WORKERS)
    effective_shuffle = min(max(1, int(shuffle_buffer)), DEFAULT_SHUFFLE_BUFFER)
    resolved = [str(Path(p).resolve()) for p in shard_paths]

    stages: list[Any] = [wds.SimpleShardList(resolved)]
    if len(resolved) > 1:
        stages.append(wds.shuffle(min(len(resolved), effective_shuffle)))
    stages.extend(
        [
            wds.split_by_node,
            wds.split_by_worker,
            open_local_shards,
            tar_file_expander,
            group_by_keys,
        ]
    )
    if split_samples and world_size > 1:
        stages.append(wds.select(RankModuloFilter(rank=rank, world_size=world_size)))
    stages.extend(
        [
            wds.shuffle(effective_shuffle),
            wds.map(decode_wds_sample),
        ]
    )

    dataset = wds.DataPipeline(*stages)
    if repeat:
        dataset = dataset.repeat()

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": effective_workers,
        "pin_memory": bool(pin_memory),
        "persistent_workers": False,
        "collate_fn": collate_wds_samples,
    }
    if effective_workers > 0:
        loader_kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return DataLoader(dataset, **loader_kwargs)
