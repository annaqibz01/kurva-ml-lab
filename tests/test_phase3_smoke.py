"""Local end-to-end Phase 3 smoke tests for data engine, model, trainer, and ONNX."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import numpy as np
import torch
from kurva_core.fields.schema import (
    FEATURE_SCHEMA_VERSION,
    FIELD_NUM_CHANNELS,
    FieldTensorSpec,
)

from data_engine.gpu_degradation import HigherOrderDegrader
from data_engine.shard_builder import build_webdataset_shards, iter_webdataset_shards
from data_engine.svg_generator import STRATA, generate_stratified_sample
from export.manifest import load_manifest
from models.contracts import BackboneConfig
from models.losses import KurvaMultiTaskLoss
from models.mobilenetv4_bifpn import KurvaPerceptionNet
from models.trainer import build_arg_parser, train_kurva_perception
from scripts.build_colab_notebook import build_notebook


def test_svg_generator_and_shards(tmp_path: Path) -> None:
    """Verify stratified SVG generation, 11-ch fp16 GT, and Zstd tar round-trip."""
    for idx in range(len(STRATA)):
        sample = generate_stratified_sample(seed=idx, size=128)
        assert sample.clean_srgb.shape == (128, 128, 3)
        assert sample.clean_srgb.dtype == np.uint8
        FieldTensorSpec(height=128, width=128).validate(sample.gt_tensor)

    shard_dir = tmp_path / "shards"
    manifest_path = build_webdataset_shards(
        shard_dir, num_samples=6, samples_per_shard=4, size=128, base_seed=10
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_samples"] == 6
    assert len(manifest["shards"]) == 2

    streamed = list(iter_webdataset_shards(sorted(shard_dir.glob("*.tar"))))
    assert len(streamed) == 6
    for img, gt in streamed:
        assert img.shape == (128, 128, 3)
        FieldTensorSpec(height=128, width=128).validate(gt)


def test_degrader_model_and_loss() -> None:
    """Verify HigherOrderDegrader, KurvaPerceptionNet, and KurvaMultiTaskLoss."""
    degrader = HigherOrderDegrader()
    x_rgb = torch.rand(2, 3, 128, 128, dtype=torch.float32)
    deg = degrader(x_rgb)
    assert deg.shape == (2, 3, 128, 128)
    assert float(deg.min()) >= 0.0 and float(deg.max()) <= 1.0

    model = KurvaPerceptionNet(BackboneConfig(pretrained=False))
    x_dual = torch.randn(2, 6, 128, 128, dtype=torch.float32)
    ctx = torch.randn(2, 16, dtype=torch.float32)
    pred = model(x_dual, global_context=ctx)
    assert pred.shape == (2, FIELD_NUM_CHANNELS, 128, 128)

    gt = torch.zeros(2, FIELD_NUM_CHANNELS, 128, 128, dtype=torch.float32)
    gt[:, 0] = 1.5
    loss, metrics = KurvaMultiTaskLoss()(pred, gt)
    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()


def test_trainer_smoke_end_to_end(tmp_path: Path) -> None:
    """Verify --smoke-test: shard build, atomic ckpt resume, ONNX export, and ORT parity."""
    args = build_arg_parser().parse_args(
        [
            "--smoke-test",
            "--no-compile",
            "--tile-size",
            "128",
            "--shard-dir",
            str(tmp_path / "shards"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--ckpt-dir",
            str(tmp_path / "ckpts"),
            "--export-dir",
            str(tmp_path / "exports"),
        ]
    )
    summary = train_kurva_perception(args)
    assert summary["steps"] == 4
    assert float(summary["onnx_max_abs_diff"]) <= 1e-4

    export_dir = tmp_path / "exports"
    assert (export_dir / "backbone_fp32.onnx").exists()
    manifest = load_manifest(export_dir / "manifest.json")
    assert manifest.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert (tmp_path / "ckpts" / "ckpt_latest.pt").exists()


def test_notebook_generator(tmp_path: Path) -> None:
    """Verify Colab notebook builds cleanly and defaults to RUN_MODE = 'smoke_test'."""
    nb_path = build_notebook(tmp_path / "kurva_v3_phase3_l4.ipynb")
    nb = nbformat.read(str(nb_path), as_version=4)
    assert len(nb.cells) >= 5
    assert 'RUN_MODE = "smoke_test"' in nb.cells[1].source
