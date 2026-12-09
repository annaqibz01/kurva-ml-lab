"""Multi-GPU DDP and single-GPU training loop with atomic resume and ONNX export."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION

from data_engine.gpu_degradation import HigherOrderDegrader
from data_engine.shard_builder import build_webdataset_shards, iter_webdataset_shards
from export.onnx_exporter import export_fp32_onnx
from models.contracts import BackboneConfig
from models.ddp_utils import (
    all_reduce_mean,
    barrier,
    cleanup_distributed,
    partition_shards,
    setup_distributed,
    unwrap_model,
    wrap_ddp_model,
)
from models.losses import KurvaMultiTaskLoss
from models.mobilenetv4_bifpn import KurvaPerceptionNet
from models.trainer_io import (
    batch_to_tensors,
    load_ckpt_if_exists,
    log_telemetry,
    save_ckpt_atomic,
)


def discover_shards(shard_dir: str | Path) -> list[Path]:
    """Discover .wds and .tar WebDataset shards deterministically."""
    root = Path(shard_dir)
    return sorted(list(root.glob("shard-*.wds")) + list(root.glob("shard-*.tar")))


def stage_shards_to_nvme(drive_shard_dir: str | Path, local_cache_dir: str | Path) -> list[Path]:
    """Copy .wds/.tar shards sequentially to local NVMe only if missing or size differs."""
    dst_dir = Path(local_cache_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for src in discover_shards(drive_shard_dir):
        dst = dst_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            tmp = dst_dir / f".{src.name}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        staged.append(dst)
    return staged


def train_kurva_perception(args: argparse.Namespace) -> dict[str, object]:
    """Run DDP/single-GPU training or --smoke-test with atomic checkpoints & ONNX export."""
    t0 = time.perf_counter()
    ctx = setup_distributed()
    try:
        shard_dir = Path(args.shard_dir)
        cache_dir = Path(args.cache_dir)
        ckpt_dir = Path(args.ckpt_dir)
        export_dir = Path(args.export_dir)

        if args.smoke_test and ctx.rank == 0 and not discover_shards(shard_dir):
            build_webdataset_shards(
                shard_dir, num_samples=16, samples_per_shard=16, size=args.tile_size
            )
        barrier(ctx)

        if ctx.rank == 0:
            stage_shards_to_nvme(shard_dir, cache_dir)
        barrier(ctx)
        shards = discover_shards(cache_dir)
        if not shards:
            raise FileNotFoundError(f"No .wds or .tar shards found in {shard_dir}")

        rank_shards, split_samples = partition_shards(shards, ctx.rank, ctx.world_size)
        samples = list(iter_webdataset_shards(rank_shards))
        if split_samples:
            samples = [s for i, s in enumerate(samples) if i % ctx.world_size == ctx.rank]
        if not samples:
            raise RuntimeError(f"Rank {ctx.rank} received 0 samples")

        cfg = BackboneConfig(pretrained=args.pretrained)
        base_model = KurvaPerceptionNet(cfg).to(
            device=ctx.device, memory_format=torch.channels_last
        )
        if ctx.device.type == "cuda" and not args.smoke_test and not args.no_compile:
            base_model = torch.compile(base_model, mode="reduce-overhead")
        model = wrap_ddp_model(base_model, ctx)

        criterion = KurvaMultiTaskLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=ctx.use_scaler)
        degrader = HigherOrderDegrader().to(ctx.device)

        start_step = load_ckpt_if_exists(ckpt_dir, model, optimizer) if args.resume else 0
        total_steps = 4 if args.smoke_test else args.max_steps
        batch_size = min(4, args.batch_size) if args.smoke_test else args.batch_size

        step = start_step
        last_loss = 0.0
        idx = 0
        model.train()
        while step < total_steps:
            batch = [samples[(idx + k) % len(samples)] for k in range(batch_size)]
            idx += batch_size
            t_step = time.perf_counter()
            x, gt = batch_to_tensors(batch, degrader, ctx.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=ctx.device.type, dtype=ctx.amp_dtype, enabled=ctx.use_amp
            ):
                pred = model(x)
            loss, _ = criterion(pred.float(), gt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            step += 1
            last_loss = float(loss.detach().item())
            dt = max(time.perf_counter() - t_step, 1e-6)
            if ctx.rank == 0 and (step % args.log_every == 0 or args.smoke_test):
                log_telemetry(
                    step,
                    last_loss,
                    (batch_size * ctx.world_size) / dt,
                    time.perf_counter() - t0,
                    ctx.device,
                )

            if args.smoke_test and step == 2:
                barrier(ctx)
                if ctx.rank == 0:
                    save_ckpt_atomic(ckpt_dir, step, model, optimizer)
                barrier(ctx)
                reloaded = load_ckpt_if_exists(ckpt_dir, model, optimizer)
                assert reloaded == 2, f"Expected reloaded step 2, got {reloaded}"
            elif not args.smoke_test and step % args.ckpt_every == 0:
                barrier(ctx)
                if ctx.rank == 0:
                    save_ckpt_atomic(ckpt_dir, step, model, optimizer)
                barrier(ctx)

        model.eval()
        with torch.no_grad():
            vx, vgt = batch_to_tensors(samples[:batch_size], degrader, ctx.device)
            with torch.autocast(
                device_type=ctx.device.type, dtype=ctx.amp_dtype, enabled=ctx.use_amp
            ):
                vpred = model(vx)
            vloss, _ = criterion(vpred.float(), vgt)
        val_loss = all_reduce_mean(float(vloss.item()), ctx)

        barrier(ctx)
        onnx_path_str = ""
        manifest_path_str = ""
        max_diff = 0.0
        if ctx.rank == 0:
            save_ckpt_atomic(ckpt_dir, step, model, optimizer)
            onnx_path, manifest_path, max_diff = export_fp32_onnx(
                unwrap_model(model),
                export_dir,
                schema_version=FEATURE_SCHEMA_VERSION,
                sample_hw=(args.tile_size, args.tile_size),
            )
            onnx_path_str = str(onnx_path)
            manifest_path_str = str(manifest_path)
        barrier(ctx)

        return {
            "rank": ctx.rank,
            "world_size": ctx.world_size,
            "steps": step,
            "train_loss": last_loss,
            "val_loss": val_loss,
            "onnx_path": onnx_path_str,
            "manifest_path": manifest_path_str,
            "onnx_max_abs_diff": max_diff,
        }
    finally:
        cleanup_distributed(ctx)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kurva v3.1 Phase 3 Trainer")
    p.add_argument("--shard-dir", type=str, default="/content/drive/MyDrive/kurva_v3/shards")
    p.add_argument("--cache-dir", type=str, default="/content/cache/shards")
    p.add_argument("--ckpt-dir", type=str, default="/content/drive/MyDrive/kurva_v3/checkpoints")
    p.add_argument("--export-dir", type=str, default="/content/drive/MyDrive/kurva_v3/exports")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = train_kurva_perception(args)
    if result.get("rank", 0) == 0:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
