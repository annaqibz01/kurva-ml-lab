"""Model architecture and mixed-precision QDQ contracts for Kurva v3.1."""

from __future__ import annotations

from kurva_core.fields.schema import (
    FEATURE_SCHEMA_VERSION,
    FIELD_NUM_CHANNELS,
    SchemaMismatchError,
)
from pydantic import BaseModel, Field, field_validator

DEFAULT_HIGH_PRECISION_HEADS: tuple[str, ...] = (
    "poly_re_c0",
    "poly_im_c0",
    "poly_re_c2",
    "poly_im_c2",
    "prob_c0",
    "prob_junc_deg3",
    "prob_endpoint",
)


class BackboneConfig(BaseModel):
    """Configuration for MobileNetV4-Conv-S + stride-1 stem + BiFPN + FiLM."""

    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    backbone_name: str = "mobilenetv4_conv_small"
    in_channels: int = Field(default=6, gt=0)
    out_channels: int = FIELD_NUM_CHANNELS
    stem_layers: int = Field(default=2, ge=1)
    stem_kernel_size: int = Field(default=3, ge=1)
    stem_channels: int = Field(default=16, gt=0)
    stem_stride: int = Field(default=1, ge=1)
    bifpn_channels: int = Field(default=64, gt=0)
    bifpn_repeats: int = Field(default=2, ge=1)
    use_film_conditioning: bool = True
    film_context_dim: int = Field(default=16, gt=0)
    pretrained: bool = False
    qdq_enabled: bool = True
    high_precision_heads: tuple[str, ...] = DEFAULT_HIGH_PRECISION_HEADS

    @field_validator("feature_schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        if value != FEATURE_SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"Model schema mismatch: expected {FEATURE_SCHEMA_VERSION}, got {value}"
            )
        return value

    @field_validator("out_channels")
    @classmethod
    def _check_out_channels(cls, value: int) -> int:
        if value != FIELD_NUM_CHANNELS:
            raise SchemaMismatchError(
                f"Model out_channels must equal {FIELD_NUM_CHANNELS}, got {value}"
            )
        return value

    @field_validator("stem_stride")
    @classmethod
    def _check_stem_stride(cls, value: int) -> int:
        if value != 1:
            raise ValueError(f"Full-resolution stem requires stride=1, got {value}")
        return value
