"""Parity and one-way dependency tests for kurva-ml-lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from kurva_core.fields.schema import (
    FEATURE_SCHEMA_VERSION,
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    SchemaMismatchError,
)

from data_engine.contracts import (
    WebDatasetShardSpec,
    pack_field_tensor_zstd,
    unpack_field_tensor_zstd,
)
from export.manifest import CalibrationMetadata, ModelReleaseManifest, load_manifest, write_manifest
from models.contracts import BackboneConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_schema_constants_imported_from_kurva_core() -> None:
    """Verify data_engine, models, and export bind to kurva_core schema constants."""
    assert FEATURE_SCHEMA_VERSION == "3.1.0"
    assert FIELD_NUM_CHANNELS == 11

    shard_spec = WebDatasetShardSpec()
    assert shard_spec.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert shard_spec.num_channels == FIELD_NUM_CHANNELS
    assert shard_spec.shard_filename(3) == "kurva-v3-train-000003.tar"

    cfg = BackboneConfig()
    assert cfg.out_channels == FIELD_NUM_CHANNELS
    assert cfg.stem_stride == 1
    assert cfg.qdq_enabled is True


def test_zstd_shard_tensor_roundtrip() -> None:
    """Verify lossless Zstd roundtrip for 256x256x11 float16 field tensors."""
    rng = np.random.default_rng(123)
    tensor = rng.uniform(-1.0, 1.0, size=(256, 256, FIELD_NUM_CHANNELS)).astype(FIELD_DTYPE)
    packed = pack_field_tensor_zstd(tensor)
    unpacked = unpack_field_tensor_zstd(packed, height=256, width=256)
    assert unpacked.dtype == FIELD_DTYPE
    assert unpacked.shape == (256, 256, FIELD_NUM_CHANNELS)
    assert np.array_equal(tensor, unpacked)


def test_release_manifest_fail_fast_version_check(tmp_path: Path) -> None:
    """Verify ModelReleaseManifest writes, loads, and rejects schema mismatches."""
    manifest = ModelReleaseManifest(
        training_commit_sha="abcdef1",
        backbone_fp32_sha256="a" * 64,
        backbone_int8_qdq_sha256="b" * 64,
        calibration=CalibrationMetadata(num_calibration_samples=512),
    )
    out = tmp_path / "manifest.json"
    write_manifest(manifest, out)
    loaded = load_manifest(out)
    assert loaded.feature_schema_version == FEATURE_SCHEMA_VERSION

    with pytest.raises(SchemaMismatchError):
        ModelReleaseManifest(
            feature_schema_version="3.0.0",
            training_commit_sha="abcdef1",
            backbone_fp32_sha256="a" * 64,
            backbone_int8_qdq_sha256="b" * 64,
            calibration=CalibrationMetadata(num_calibration_samples=512),
        )


def test_no_duplicated_color_or_geometry_modules() -> None:
    """Verify kurva-ml-lab does not duplicate canonical color or geometry packages."""
    for forbidden_dir in ("kurva_core", "kurva_eval", "color", "fields"):
        assert not (REPO_ROOT / forbidden_dir).exists(), (
            f"Duplicated canonical directory {forbidden_dir!r} found in kurva-ml-lab"
        )
