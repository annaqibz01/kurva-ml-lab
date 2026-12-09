"""Unit and integration tests for Kaggle notebooks, shard seed disjointness, and DDP."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import torch
import webdataset as wds

import models.trainer as trainer_mod
from data_engine.shard_builder import build_webdataset_shards
from models.ddp_utils import DistributedContext, partition_shards
from models.trainer import build_arg_parser, discover_shards, train_kurva_perception
from scripts.build_kaggle_notebooks import build_all_notebooks


def test_kaggle_notebooks_valid_nbformat_and_ast(tmp_path: Path) -> None:
    generated = build_all_notebooks(tmp_path)
    expected_names = [
        "01a_kurva_v3_datagen_00_10.ipynb",
        "01b_kurva_v3_datagen_10_20.ipynb",
        "01c_kurva_v3_datagen_20_30.ipynb",
        "02_kurva_v3_train.ipynb",
    ]
    assert [p.name for p in generated] == expected_names

    for nb_path in generated:
        nb = nbformat.read(str(nb_path), as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 2
        for cell in code_cells:
            ast.parse(cell.source)

    batch_specs = [
        (generated[0], 0, 10, "kurva-v3-wds-01"),
        (generated[1], 10, 20, "kurva-v3-wds-02"),
        (generated[2], 20, 30, "kurva-v3-wds-03"),
    ]
    for nb_path, start_s, end_s, ds_name in batch_specs:
        datagen_nb = nbformat.read(str(nb_path), as_version=4)
        datagen_src = "\n".join(c.source for c in datagen_nb.cells if c.cell_type == "code")
        assert f"START_SHARD = {start_s}" in datagen_src
        assert f"END_SHARD = {end_s}" in datagen_src
        assert "SAMPLES_PER_SHARD = 1000" in datagen_src
        assert f'DATASET_NAME = "{ds_name}"' in datagen_src
        assert "base_seed = idx * SAMPLES_PER_SHARD" in datagen_src
        assert "shard-{idx:06d}.wds" in datagen_src

    train_nb = nbformat.read(str(generated[3]), as_version=4)
    train_src = "\n".join(c.source for c in train_nb.cells if c.cell_type == "code")
    assert "torchrun" in train_src
    assert "kurva_ml_lab.models.trainer" in train_src
    assert "shard-*.wds" in train_src
    assert "ProcessPoolExecutor" not in train_src
    assert "FEATURE_SCHEMA_VERSION" in train_src
    assert "FIELD_NUM_CHANNELS == 11" in train_src


def test_deterministic_shard_seed_disjointness() -> None:
    samples_per_shard = 1000
    all_seeds: set[int] = set()
    for shard_idx in range(30):
        base_seed = shard_idx * samples_per_shard
        shard_seeds = {base_seed + offset for offset in range(samples_per_shard)}
        assert all_seeds.isdisjoint(shard_seeds)
        all_seeds.update(shard_seeds)
    assert len(all_seeds) == 30_000


def test_partition_shards_disjoint_across_ranks(tmp_path: Path) -> None:
    shards = [tmp_path / f"shard-{i:06d}.wds" for i in range(6)]
    r0, split0 = partition_shards(shards, rank=0, world_size=2)
    r1, split1 = partition_shards(shards, rank=1, world_size=2)
    assert not split0 and not split1
    assert len(r0) == 3 and len(r1) == 3
    assert set(r0).isdisjoint(set(r1))
    assert set(r0) | set(r1) == set(shards)


def test_single_process_trainer_max_steps_two(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    build_webdataset_shards(shard_dir, num_samples=4, samples_per_shard=4, size=64, base_seed=0)
    args = build_arg_parser().parse_args(
        [
            "--shard-dir", str(shard_dir),
            "--cache-dir", str(tmp_path / "cache"),
            "--ckpt-dir", str(tmp_path / "ckpt"),
            "--export-dir", str(tmp_path / "export"),
            "--max-steps", "2",
            "--batch-size", "2",
            "--tile-size", "64",
            "--log-every", "1",
            "--ckpt-every", "2",
            "--no-compile",
        ]
    )
    res = train_kurva_perception(args)
    assert res["steps"] == 2
    assert res["world_size"] == 1
    assert Path(str(res["onnx_path"])).exists()
    assert Path(str(res["manifest_path"])).exists()


def test_multirank_shard_partition_and_rank0_only_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    shard_dir = tmp_path / "shards"
    for idx in range(4):
        sub = tmp_path / f"tmp_{idx}"
        build_webdataset_shards(
            sub, num_samples=2, samples_per_shard=2, size=64, base_seed=idx * 2
        )
        shard_dir.mkdir(parents=True, exist_ok=True)
        (sub / "shard-000000.wds").replace(shard_dir / f"shard-{idx:06d}.wds")

    observed_shards: dict[int, list[Path]] = {}
    orig_partition = trainer_mod.partition_shards

    def _spy_partition(shards: list[Path], rank: int, world_size: int) -> tuple[list[Path], bool]:
        assigned, split = orig_partition(shards, rank, world_size)
        observed_shards[rank] = assigned
        return assigned, split

    monkeypatch.setattr(trainer_mod, "partition_shards", _spy_partition)
    monkeypatch.setattr(trainer_mod, "barrier", lambda ctx: None)
    monkeypatch.setattr(trainer_mod, "cleanup_distributed", lambda ctx: None)
    monkeypatch.setattr(trainer_mod, "all_reduce_mean", lambda val, ctx: val)
    monkeypatch.setattr(trainer_mod, "wrap_ddp_model", lambda m, ctx: m)

    # Simulate Rank 1 first: must emit NO checkpoint or ONNX artifacts.
    rank1_ctx = DistributedContext(
        rank=1, local_rank=1, world_size=2, is_distributed=True,
        device=torch.device("cpu"), amp_dtype=torch.float32,
        use_amp=False, use_scaler=False,
    )
    monkeypatch.setattr(trainer_mod, "setup_distributed", lambda: rank1_ctx)
    ckpt_dir_1 = tmp_path / "ckpt_r1"
    export_dir_1 = tmp_path / "export_r1"
    args_r1 = build_arg_parser().parse_args(
        [
            "--shard-dir", str(shard_dir),
            "--cache-dir", str(shard_dir),
            "--ckpt-dir", str(ckpt_dir_1),
            "--export-dir", str(export_dir_1),
            "--max-steps", "2",
            "--batch-size", "2",
            "--tile-size", "64",
            "--no-compile",
        ]
    )
    res_r1 = train_kurva_perception(args_r1)
    assert res_r1["onnx_path"] == ""
    assert res_r1["manifest_path"] == ""
    assert not (ckpt_dir_1 / "ckpt_latest.pt").exists()
    assert not export_dir_1.exists()

    # Simulate Rank 0: must emit checkpoint, ONNX, and manifest; shards disjoint from Rank 1.
    rank0_ctx = DistributedContext(
        rank=0, local_rank=0, world_size=2, is_distributed=True,
        device=torch.device("cpu"), amp_dtype=torch.float32,
        use_amp=False, use_scaler=False,
    )
    monkeypatch.setattr(trainer_mod, "setup_distributed", lambda: rank0_ctx)
    ckpt_dir_0 = tmp_path / "ckpt_r0"
    export_dir_0 = tmp_path / "export_r0"
    args_r0 = build_arg_parser().parse_args(
        [
            "--shard-dir", str(shard_dir),
            "--cache-dir", str(shard_dir),
            "--ckpt-dir", str(ckpt_dir_0),
            "--export-dir", str(export_dir_0),
            "--max-steps", "2",
            "--batch-size", "2",
            "--tile-size", "64",
            "--no-compile",
        ]
    )
    res_r0 = train_kurva_perception(args_r0)
    assert (ckpt_dir_0 / "ckpt_latest.pt").exists()
    assert Path(str(res_r0["onnx_path"])).exists()
    assert Path(str(res_r0["manifest_path"])).exists()
    assert set(observed_shards[0]).isdisjoint(set(observed_shards[1]))
    assert len(observed_shards[0]) == 2 and len(observed_shards[1]) == 2


def test_wds_shard_creation_discovery_and_webdataset_iteration(
    tmp_path: Path, monkeypatch
) -> None:
    shard_dir = tmp_path / "shards"
    build_webdataset_shards(
        shard_dir, num_samples=4, samples_per_shard=2, size=64, base_seed=100
    )
    discovered = discover_shards(shard_dir)
    assert [p.name for p in discovered] == ["shard-000000.wds", "shard-000001.wds"]

    monkeypatch.chdir(shard_dir)
    samples = list(wds.WebDataset("shard-{000000..000001}.wds", shardshuffle=False))
    assert [s["__key__"] for s in samples] == ["00000000", "00000001", "00000002", "00000003"]
    for sample in samples:
        for ext in ("svg", "png", "gt.zst", "json"):
            assert ext in sample and len(sample[ext]) > 0
