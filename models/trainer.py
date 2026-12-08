"""L4-optimized training loop with NVMe shard staging, atomic resume, and smoke-test."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from kurva_core.color.spaces import preprocess_dual_space
from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION

from data_engine.gpu_degradation import HigherOrderDegrader
from data_engine.shard_builder import build_webdataset_shards, iter_webdataset_shards
from export.onnx_exporter import export_fp32_onnx
from models.contracts import BackboneConfig
from models.losses import KurvaMultiTaskLoss
from models.mobilenetv4_bifpn import KurvaPerceptionNet


def stage_shards_to_nvme(drive_shard_dir: str | Path, local_cache_dir: str | Path) -> list[Path]:
    """Copy .tar shards sequentially to local NVMe only if missing or size differs."""
    src_dir = Path(drive_shard_dir)
    dst_dir = Path(local_cache_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for src in sorted(src_dir.glob("*.tar")):
        dst = dst_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            tmp = dst_dir / f".{src.name}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        staged.append(dst)
    return staged


def _select_device_and_dtype() -> tuple[torch.device, torch.dtype, bool]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32, False
    device = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:  # Ampere / Ada (L4) -> BF16 + TF32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return device, torch.bfloat16, True
    return device, torch.float16, True


def _save_ckpt_atomic(
    ckpt_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / "ckpt_latest.pt"
    tmp = ckpt_dir / "ckpt.tmp"
    raw_model = getattr(model, "_orig_mod", model)
    torch.save(
        {
            "step": step,
            "model_state": raw_model.state_dict(),
            "optim_state": optimizer.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, target)
    return target


def _load_ckpt_if_exists(
    ckpt_dir: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    target = ckpt_dir / "ckpt_latest.pt"
    if not target.exists():
        return 0
    payload = torch.load(target, map_location="cpu", weights_only=True)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optim_state"])
    return int(payload["step"])


def _batch_to_tensors(
    batch: list[tuple[np.ndarray, np.ndarray]],
    degrader: HigherOrderDegrader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_rgb = np.stack([b[0] for b in batch], axis=0)
    rgb_t = torch.from_numpy(clean_rgb).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    deg_t = degrader(rgb_t)
    deg_np = (deg_t.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
    dual_list = []
    for img in deg_np:
        dual = preprocess_dual_space(img)
        dual_list.append(np.concatenate([dual.linear_rgb, dual.oklab], axis=-1))
    x_np = np.stack(dual_list, axis=0)
    x = torch.from_numpy(x_np).permute(0, 3, 1, 2).contiguous().to(
        device, memory_format=torch.channels_last
    )
    gt_np = np.stack([b[1] for b in batch], axis=0).astype(np.float32)
    gt = torch.from_numpy(gt_np).permute(0, 3, 1, 2).contiguous().to(device)
    return x, gt


def _log_telemetry(
    step: int, loss_total: float, img_per_sec: float, elapsed: float, device: torch.device
) -> None:
    vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    rec = {
        "step": step,
        "loss_total": round(loss_total, 5),
        "img_per_sec": round(img_per_sec, 2),
        "vram_peak_mb": round(vram_mb, 1),
        "elapsed_sec": round(elapsed, 2),
    }
    print(json.dumps(rec), flush=True)


def train_kurva_perception(args: argparse.Namespace) -> dict[str, object]:
    """Run L4 training or --smoke-test end-to-end with atomic checkpoints & ONNX export."""
    t0 = time.perf_counter()
    device, amp_dtype, use_amp = _select_device_and_dtype()
    shard_dir = Path(args.shard_dir)
    cache_dir = Path(args.cache_dir)
    ckpt_dir = Path(args.ckpt_dir)
    export_dir = Path(args.export_dir)

    if args.smoke_test and not list(shard_dir.glob("*.tar")):
        build_webdataset_shards(
            shard_dir, num_samples=16, samples_per_shard=16, size=args.tile_size
        )

    shards = stage_shards_to_nvme(shard_dir, cache_dir)
    if not shards:
        raise FileNotFoundError(f"No .tar shards found in {shard_dir}")

    cfg = BackboneConfig(pretrained=args.pretrained)
    model = KurvaPerceptionNet(cfg).to(device=device, memory_format=torch.channels_last)
    if device.type == "cuda" and not args.smoke_test and not args.no_compile:
        model = torch.compile(model, mode="reduce-overhead")

    criterion = KurvaMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    degrader = HigherOrderDegrader().to(device)

    start_step = _load_ckpt_if_exists(ckpt_dir, model, optimizer) if args.resume else 0
    total_steps = 4 if args.smoke_test else args.max_steps
    batch_size = min(4, args.batch_size) if args.smoke_test else args.batch_size

    samples = list(iter_webdataset_shards(shards))
    step = start_step
    last_loss = 0.0
    idx = 0

    model.train()
    while step < total_steps:
        batch = [samples[(idx + k) % len(samples)] for k in range(batch_size)]
        idx += batch_size
        t_step = time.perf_counter()
        x, gt = _batch_to_tensors(batch, degrader, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(x)
        loss, _ = criterion(pred, gt)
        loss.backward()
        optimizer.step()

        step += 1
        last_loss = float(loss.detach().item())
        dt = max(time.perf_counter() - t_step, 1e-6)
        if step % args.log_every == 0 or args.smoke_test:
            _log_telemetry(step, last_loss, batch_size / dt, time.perf_counter() - t0, device)

        if args.smoke_test and step == 2:
            _save_ckpt_atomic(ckpt_dir, step, model, optimizer)
            reloaded = _load_ckpt_if_exists(ckpt_dir, model, optimizer)
            assert reloaded == 2, f"Expected reloaded step 2, got {reloaded}"
        elif not args.smoke_test and step % args.ckpt_every == 0:
            _save_ckpt_atomic(ckpt_dir, step, model, optimizer)

    # Validation step
    model.eval()
    with torch.no_grad():
        vx, vgt = _batch_to_tensors(samples[:batch_size], degrader, device)
        vpred = model(vx)
        vloss, _ = criterion(vpred, vgt)

    _save_ckpt_atomic(ckpt_dir, step, model, optimizer)
    raw_model = getattr(model, "_orig_mod", model)
    onnx_path, manifest_path, max_diff = export_fp32_onnx(
        raw_model,
        export_dir,
        schema_version=FEATURE_SCHEMA_VERSION,
        sample_hw=(args.tile_size, args.tile_size),
    )
    return {
        "steps": step,
        "train_loss": last_loss,
        "val_loss": float(vloss.item()),
        "onnx_path": str(onnx_path),
        "manifest_path": str(manifest_path),
        "onnx_max_abs_diff": max_diff,
    }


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
    train_kurva_perception(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
