"""Synthetic SVG engine and WebDataset shard contracts for Kurva v3.1."""

from __future__ import annotations

from data_engine.contracts import (
    WebDatasetShardSpec,
    pack_field_tensor_zstd,
    unpack_field_tensor_zstd,
)

__all__ = [
    "WebDatasetShardSpec",
    "pack_field_tensor_zstd",
    "unpack_field_tensor_zstd",
]
