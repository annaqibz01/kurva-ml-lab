"""Colab sharded WebDataset contracts and one-way kurva-core schema bridge."""

from __future__ import annotations

import numpy as np
import zstandard as zstd
from kurva_core.color.spaces import DualColorSpace, preprocess_dual_space
from kurva_core.fields.schema import (
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    UDF_TRUNCATION_PX,
    FieldTensorSpec,
    SchemaMismatchError,
)
from pydantic import BaseModel, Field, field_validator


def prepare_dual_color_inputs(image_srgb: np.ndarray) -> DualColorSpace:
    """Delegate Stage 0 dual color-space preprocessing to canonical kurva_core."""
    return preprocess_dual_space(image_srgb)


def pack_field_tensor_zstd(tensor: np.ndarray, level: int = 3) -> bytes:
    """Validate (H, W, 11) float16 field tensor and compress raw bytes with Zstd."""
    if tensor.ndim != 3:
        raise SchemaMismatchError(f"Expected 3D tensor (H, W, 11), got ndim={tensor.ndim}")
    h, w, _ = tensor.shape
    FieldTensorSpec(height=h, width=w).validate(tensor)
    compressor = zstd.ZstdCompressor(level=level)
    return compressor.compress(np.ascontiguousarray(tensor).tobytes())


def unpack_field_tensor_zstd(
    payload: bytes, height: int = 256, width: int = 256
) -> np.ndarray:
    """Decompress Zstd payload and validate against the canonical (H, W, 11) fp16 spec."""
    decompressor = zstd.ZstdDecompressor()
    raw = decompressor.decompress(payload)
    expected_bytes = height * width * FIELD_NUM_CHANNELS * FIELD_DTYPE.itemsize
    if len(raw) != expected_bytes:
        raise SchemaMismatchError(
            f"Decompressed byte size mismatch: expected {expected_bytes}, got {len(raw)}"
        )
    tensor = np.frombuffer(raw, dtype=FIELD_DTYPE).reshape(
        (height, width, FIELD_NUM_CHANNELS)
    )
    FieldTensorSpec(height=height, width=width).validate(tensor)
    return tensor.copy()


class WebDatasetShardSpec(BaseModel):
    """WebDataset shard layout for Drive -> Colab /content/cache NVMe streaming."""

    dataset_name: str = "kurva-v3-train"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    num_channels: int = FIELD_NUM_CHANNELS
    udf_truncation_px: float = UDF_TRUNCATION_PX
    tile_height: int = Field(default=256, gt=0)
    tile_width: int = Field(default=256, gt=0)
    samples_per_shard: int = Field(default=1000, gt=0)
    compression: str = "zstd"

    @field_validator("feature_schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        if value != FEATURE_SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"Shard schema mismatch: expected {FEATURE_SCHEMA_VERSION}, got {value}"
            )
        return value

    @field_validator("num_channels")
    @classmethod
    def _check_num_channels(cls, value: int) -> int:
        if value != FIELD_NUM_CHANNELS:
            raise SchemaMismatchError(
                f"Channel count mismatch: expected {FIELD_NUM_CHANNELS}, got {value}"
            )
        return value

    def shard_filename(self, shard_index: int) -> str:
        """Return zero-padded WebDataset .tar filename for a shard index."""
        if shard_index < 0:
            raise ValueError(f"shard_index must be non-negative, got {shard_index}")
        return f"{self.dataset_name}-{shard_index:06d}.tar"

    @classmethod
    def validate_metadata(cls, metadata: dict[str, object]) -> "WebDatasetShardSpec":
        """Validate parsed shard metadata JSON against the canonical schema."""
        return cls.model_validate(metadata)
