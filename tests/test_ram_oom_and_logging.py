"""Tests for bounded host RAM WebDataset loading, real-time logging, and DDP config."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import torch
import torch.distributed as dist

from data_engine.shard_builder import build_webdataset_shards
from models import ddp_utils
from models.trainer import build_arg_parser, train_kurva_perception
from models.trainer_io import configure_line_buffered_stdout, log_telemetry
from models.wds_loader import DEFAULT_SHUFFLE_BUFFER, build_wds_dataloader


def test_wds_dataloader_bounds_workers_and_shuffle(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    build_webdataset_shards(shard_dir, num_samples=4, samples_per_shard=4, size=64, base_seed=7)
    shard = shard_dir / "shard-000000.wds"

    loader = build_wds_dataloader(
        [shard],
        batch_size=2,
        num_workers=8,
        shuffle_buffer=2000,
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True,
        repeat=False,
    )
    assert DEFAULT_SHUFFLE_BUFFER == 128
    assert loader.num_workers == 1
    assert loader.prefetch_factor == 2
    assert loader.pin_memory is True
    assert loader.persistent_workers is False

    batch = next(iter(loader))
    assert len(batch) == 2
    assert batch[0][0].shape == (64, 64, 3)


def test_line_buffered_stdout_and_telemetry(capsys, monkeypatch) -> None:
    calls: list[bool] = []

    class _DummyStdout:
        def reconfigure(self, *, line_buffering: bool = False) -> None:
            calls.append(line_buffering)

    monkeypatch.setattr("sys.stdout", _DummyStdout())
    configure_line_buffered_stdout()
    assert calls == [True]

    monkeypatch.undo()
    log_telemetry(25, 0.123456, 42.0, 1.5, torch.device("cpu"), lr=3e-4)
    out = capsys.readouterr().out.strip()
    rec = json.loads(out)
    assert rec["step"] == 25
    assert rec["loss"] == 0.12346
    assert rec["lr"] == 3e-4
    assert rec["samples_per_sec"] == 42.0
    assert "rss_mb" in rec


def test_trainer_defaults_and_no_cache_copy(tmp_path: Path) -> None:
    defaults = build_arg_parser().parse_args([])
    assert defaults.log_every == 25
    assert defaults.ckpt_every == 500
    assert defaults.num_workers == 1
    assert defaults.shuffle_buffer == 128

    shard_dir = tmp_path / "shards"
    cache_dir = tmp_path / "empty_cache"
    build_webdataset_shards(shard_dir, num_samples=4, samples_per_shard=4, size=64, base_seed=11)
    args = build_arg_parser().parse_args(
        [
            "--shard-dir", str(shard_dir),
            "--cache-dir", str(cache_dir),
            "--ckpt-dir", str(tmp_path / "ckpt"),
            "--export-dir", str(tmp_path / "export"),
            "--max-steps", "1",
            "--batch-size", "2",
            "--tile-size", "64",
            "--no-compile",
        ]
    )
    res = train_kurva_perception(args)
    assert res["steps"] == 1
    assert not cache_dir.exists()


def test_notebook_02_env_vars_and_nbformat_v4() -> None:
    nb_path = Path("notebooks/02_kurva_v3_train.ipynb")
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)
    cell2_src = nb.cells[2].source
    for key in (
        "PYTHONUNBUFFERED",
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
        "torchrun",
    ):
        assert key in cell2_src


def test_ddp_init_passes_device_id(monkeypatch) -> None:
    recorded: dict[str, object] = {}
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda idx: recorded.setdefault("set_device", idx)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    def _fake_init_process_group(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(dist, "init_process_group", _fake_init_process_group)
    ctx = ddp_utils.setup_distributed()
    assert recorded["set_device"] == 1
    assert recorded["backend"] == "nccl"
    assert recorded["device_id"] == torch.device("cuda:1")
    assert ctx.device == torch.device("cuda", 1)
