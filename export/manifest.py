"""ONNX FP32/INT8-QDQ release manifest with fail-fast schema and checksum validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION, SchemaMismatchError
from pydantic import BaseModel, Field, field_validator


class CalibrationMetadata(BaseModel):
    """INT8 QDQ calibration dataset and quantizer metadata."""

    method: str = "MinMax"
    num_calibration_samples: int = Field(gt=0)
    per_channel_weights: bool = True
    fp16_final_heads: bool = True


class ModelReleaseManifest(BaseModel):
    """Release manifest binding ONNX artifacts to a canonical kurva_core schema."""

    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    training_commit_sha: str = Field(min_length=7)
    backbone_fp32_filename: str = "backbone_fp32.onnx"
    backbone_fp32_sha256: str = Field(min_length=64, max_length=64)
    backbone_int8_qdq_filename: str = "backbone_int8_qdq.onnx"
    backbone_int8_qdq_sha256: str = Field(min_length=64, max_length=64)
    calibration: CalibrationMetadata

    @field_validator("feature_schema_version")
    @classmethod
    def _check_schema_version(cls, value: str) -> str:
        if value != FEATURE_SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"Manifest schema mismatch: expected {FEATURE_SCHEMA_VERSION}, got {value}"
            )
        return value


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(manifest: ModelReleaseManifest, output_path: Path) -> None:
    """Serialize a validated ModelReleaseManifest to manifest.json."""
    output_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def load_manifest(manifest_path: Path) -> ModelReleaseManifest:
    """Load and validate manifest.json, failing fast on schema mismatch."""
    return ModelReleaseManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
