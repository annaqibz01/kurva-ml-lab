"""Unit tests for QAT residual models, features, degradations, and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data_factory.degradations import (
    apply_fbcnn_double_jpeg,
    apply_subpixel_downsample,
    synthesize_matte_alpha_halo,
)
from data_factory.synthetic_contours import generate_corner_dataset
from export.kmlp_exporter import (
    compute_feature_schema_hash,
    export_kmlp_v1,
    read_kmlp_v1,
    run_kmlp_inference,
)
from features.corner_features import CORNER_FEATURE_NAMES, extract_corner_features_48
from features.corner_oklab import rgb_to_oklab_planes
from features.profile_features import PROFILE_FEATURE_NAMES, extract_profile_features_64
from features.verify_parity import verify_parity_payload
from models.qat_mlp import ResidualQatMlp
from train.calibrate import optimize_temperature


def test_residual_qat_mlp_consistency(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = ResidualQatMlp(dims=[16, 24, 24, 4], model_kind=1, dropout=0.0, qat_enabled=True)
    model.set_input_norm(np.linspace(-0.5, 0.5, 16), np.linspace(0.8, 1.5, 16))
    model.eval()
    layers = model.export_quantized_layers()
    assert layers[0][3] == 0  # input layer has no residual
    assert layers[1][3] == 1  # has_residual == 1 on 24 -> 24 hidden layer
    assert layers[2][3] == 0  # output layer has no residual

    out_path = export_kmlp_v1(
        path=tmp_path / "res.bin",
        model_kind=1,
        feature_schema_hash=12345,
        layers=layers,
        temperature=1.0,
    )
    x = torch.randn(6, 16)
    with torch.no_grad():
        y_pt = model(x).numpy()
    y_bin = run_kmlp_inference(read_kmlp_v1(out_path), x.numpy())
    assert float(np.max(np.abs(y_pt - y_bin))) < 5e-2


def test_corner_and_profile_features_finite() -> None:
    assert len(CORNER_FEATURE_NAMES) == 48
    assert len(PROFILE_FEATURE_NAMES) == 64

    x_corner, y_corner = generate_corner_dataset(num_samples=20, seed=99)
    assert x_corner.shape == (20, 48)
    assert y_corner.shape == (20,)
    assert np.all(np.isfinite(x_corner))

    rng = np.random.default_rng(99)
    rgba = rng.uniform(0.0, 1.0, size=(32, 32, 4)).astype(np.float32)
    prof = extract_profile_features_64(rgba)
    assert prof.shape == (64,)
    assert np.all(np.isfinite(prof))

    assert compute_feature_schema_hash(CORNER_FEATURE_NAMES) == 0x850FD42A4B6B8373
    assert compute_feature_schema_hash(PROFILE_FEATURE_NAMES) == 0x47191A7F8523AA7A

    pts = np.array([[float(i), 0.0 if i <= 8 else float(i - 8)] for i in range(17)], dtype=np.float64)
    oklab = rgb_to_oklab_planes(rgba[..., :3])
    c_fwd = extract_corner_features_48(pts, 8, closed=False, oklab_planes=oklab)
    c_rev = extract_corner_features_48(pts[::-1], 8, closed=False, oklab_planes=oklab)
    assert c_fwd.shape == (48,) and np.all(np.isfinite(c_fwd))
    assert c_rev.shape == (48,) and np.all(np.isfinite(c_rev))


def test_parity_verifier_tolerance() -> None:
    rng = np.random.default_rng(5)
    img = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(np.float32)
    feats = extract_profile_features_64(img)
    ok_payload = {"profile": [{"image": img.tolist(), "features": feats.tolist()}]}
    report = verify_parity_payload(ok_payload, tol=1e-5)
    assert report["max_profile_diff"] < 1e-5

    bad_payload = {"profile": [{"image": img.tolist(), "features": (feats + 1e-3).tolist()}]}
    with pytest.raises(AssertionError):
        verify_parity_payload(bad_payload, tol=1e-5)


def test_degradations_bounds_and_calibration() -> None:
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
    degraded, q_dom = apply_fbcnn_double_jpeg(img, rng)
    assert degraded.shape == (32, 32, 3)
    assert 0.0 <= float(degraded.min()) <= float(degraded.max()) <= 1.0
    assert 0.20 <= q_dom <= 0.95

    down = apply_subpixel_downsample(img, factor=0.5, kernel="linear_light")
    assert down.shape == (16, 16, 3)
    assert np.all(np.isfinite(down))

    alpha = np.linspace(0.0, 1.0, 32, dtype=np.float32)[None, :].repeat(32, axis=0)
    halo = synthesize_matte_alpha_halo(img, alpha, matte_mode="dark")
    assert halo.shape == (32, 32, 4)
    assert 0.0 <= float(halo.min()) <= float(halo.max()) <= 1.0

    logits = rng.normal(0.0, 2.0, size=(100, 4))
    labels = rng.integers(0, 4, size=(100,))
    t_star, ece = optimize_temperature(logits, labels)
    assert 0.05 <= t_star <= 10.0
    assert np.isfinite(ece)
