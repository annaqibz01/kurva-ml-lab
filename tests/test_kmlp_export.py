"""Unit tests for KMLP v1 binary format, 64-byte alignment, and round-trip integrity."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import torch

from export.kmlp_exporter import (
    MODEL_KIND_CORNER,
    MODEL_KIND_PROFILE,
    compute_feature_schema_hash,
    export_kmlp_v1,
    read_kmlp_v1,
    run_kmlp_inference,
)
from features.corner_features import CORNER_FEATURE_NAMES
from features.profile_features import PROFILE_FEATURE_NAMES
from models.qat_mlp import build_corner_mlp, build_profile_mlp


def test_fnv1a_schema_hash_deterministic() -> None:
    h1 = compute_feature_schema_hash(CORNER_FEATURE_NAMES)
    h2 = compute_feature_schema_hash(list(CORNER_FEATURE_NAMES))
    h3 = compute_feature_schema_hash(PROFILE_FEATURE_NAMES)
    assert h1 == h2
    assert h1 != h3
    assert 0 < h1 < (1 << 64)


def test_kmlp_header_and_64_byte_alignment(tmp_path: Path) -> None:
    model = build_corner_mlp(dropout=0.0, qat_enabled=True)
    model.eval()
    out_file = tmp_path / "corner_test.bin"
    schema_hash = compute_feature_schema_hash(CORNER_FEATURE_NAMES)
    export_kmlp_v1(
        path=out_file,
        model_kind=MODEL_KIND_CORNER,
        feature_schema_hash=schema_hash,
        layers=model.export_quantized_layers(),
        temperature=1.25,
    )
    raw = out_file.read_bytes()
    assert len(raw) % 64 == 0
    magic, version, kind, parsed_hash, num_layers, temp, reserved = struct.unpack_from(
        "<4sIIQIfI", raw, 0
    )
    assert magic == b"KMLP"
    assert version == 1
    assert kind == MODEL_KIND_CORNER
    assert parsed_hash == schema_hash
    assert num_layers == 5
    assert abs(temp - 1.25) < 1e-6
    assert reserved == 0


def test_corner_and_profile_roundtrip_and_sizes(tmp_path: Path) -> None:
    torch.manual_seed(7)
    corner = build_corner_mlp(dropout=0.0, qat_enabled=True)
    corner.eval()
    c_path = export_kmlp_v1(
        path=tmp_path / "corner.bin",
        model_kind=MODEL_KIND_CORNER,
        feature_schema_hash=compute_feature_schema_hash(CORNER_FEATURE_NAMES),
        layers=corner.export_quantized_layers(),
        temperature=0.95,
    )
    c_size = c_path.stat().st_size
    assert 220_000 <= c_size <= 240_000

    x_c = torch.randn(8, 36)
    with torch.no_grad():
        y_torch = corner(x_c).numpy()
    y_bin = run_kmlp_inference(read_kmlp_v1(c_path), x_c.numpy())
    assert float(np.max(np.abs(y_torch - y_bin))) < 1e-4

    profile = build_profile_mlp(dropout=0.0, qat_enabled=True)
    profile.eval()
    p_path = export_kmlp_v1(
        path=tmp_path / "profile.bin",
        model_kind=MODEL_KIND_PROFILE,
        feature_schema_hash=compute_feature_schema_hash(PROFILE_FEATURE_NAMES),
        layers=profile.export_quantized_layers(),
        temperature=1.10,
    )
    p_size = p_path.stat().st_size
    assert 1_700_000 <= p_size <= 1_850_000

    x_p = torch.randn(4, 64)
    with torch.no_grad():
        yp_torch = profile(x_p).numpy()
    yp_bin = run_kmlp_inference(read_kmlp_v1(p_path), x_p.numpy())
    assert float(np.max(np.abs(yp_torch - yp_bin))) < 1e-4
