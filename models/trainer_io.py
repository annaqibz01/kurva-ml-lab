"""Checkpointing, tensor batching, and telemetry helpers for Kurva trainer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from kurva_core.color.spaces import preprocess_dual_space

from data_engine.gpu_degradation import HigherOrderDegrader
from models.ddp_utils import unwrap_model


def save_ckpt_atomic(
    ckpt_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Path:
    """Atomically write checkpoint to ckpt.tmp then os.replace to ckpt_latest.pt."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / "ckpt_latest.pt"
    tmp = ckpt_dir / "ckpt.tmp"
    raw_model = unwrap_model(model)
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


def load_ckpt_if_exists(
    ckpt_dir: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    """Load ckpt_latest.pt if present and return saved step, else 0."""
    target = ckpt_dir / "ckpt_latest.pt"
    if not target.exists():
        return 0
    payload = torch.load(target, map_location="cpu", weights_only=True)
    raw_model = unwrap_model(model)
    raw_model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optim_state"])
    return int(payload["step"])


def batch_to_tensors(
    batch: list[tuple[np.ndarray, np.ndarray]],
    degrader: HigherOrderDegrader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply GPU degradation and dual-space preprocessing to a batch."""
    clean_rgb = np.stack([b[0] for b in batch], axis=0)
    rgb_t = (
        torch.from_numpy(clean_rgb).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
    )
    deg_t = degrader(rgb_t)
    deg_np = (deg_t.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
    dual_list = []
    for img in deg_np:
        dual = preprocess_dual_space(img)
        dual_list.append(np.concatenate([dual.linear_rgb, dual.oklab], axis=-1))
    x_np = np.stack(dual_list, axis=0)
    x = (
        torch.from_numpy(x_np)
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device, memory_format=torch.channels_last)
    )
    gt_np = np.stack([b[1] for b in batch], axis=0).astype(np.float32)
    gt = torch.from_numpy(gt_np).permute(0, 3, 1, 2).contiguous().to(device)
    return x, gt


def configure_line_buffered_stdout() -> None:
    """Configure stdout for line-buffered real-time logging."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(line_buffering=True)


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MB."""
    try:
        import psutil  # type: ignore[import-untyped]

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024 * 1024)
    except Exception:
        pass
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(int(parts[1])) / 1024.0
    return 0.0


def log_telemetry(
    step: int,
    loss_total: float,
    img_per_sec: float,
    elapsed: float,
    device: torch.device,
    lr: float = 0.0,
) -> None:
    """Print JSON telemetry line for the current step with flush=True."""
    vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    rec = {
        "step": step,
        "loss": round(loss_total, 5),
        "lr": lr,
        "samples_per_sec": round(img_per_sec, 1),
        "rss_mb": round(get_process_rss_mb(), 1),
        "elapsed_s": round(elapsed, 2),
        "vram_peak_mb": round(vram_mb, 1),
    }
    print(json.dumps(rec), flush=True)


def evaluate_val_loss(
    model: torch.nn.Module,
    val_batch: list[tuple[np.ndarray, np.ndarray]],
    degrader: HigherOrderDegrader,
    criterion: torch.nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> float:
    """Run one no-grad validation batch and return scalar loss."""
    model.eval()
    with torch.no_grad():
        vx, vgt = batch_to_tensors(val_batch, degrader, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            vpred = model(vx)
        vloss, _ = criterion(vpred.float(), vgt)
        val = float(vloss.item())
    del vx, vgt, vpred, vloss
    return val
