"""Two-stage FP32 -> Per-Channel INT8 QAT training engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class StageMetrics:
    """Summary metrics from two-stage FP32 -> INT8 QAT training."""

    fp32_val_acc: float
    qat_val_acc: float
    dead_channels: int
    best_checkpoint: Path


def build_decoupled_adamw(model: nn.Module, lr: float, weight_decay: float = 1e-4) -> torch.optim.AdamW:
    """Create AdamW with weight_decay strictly on weight matrices and 0.0 on biases."""
    decay = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith("bias")]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("bias")]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


@torch.no_grad()
def count_dead_channels(model: nn.Module, sample_x: torch.Tensor) -> int:
    """Count hidden channels with near-zero weight norm or zero activation variance."""
    model.eval()
    dead = 0
    h = sample_x[: min(512, len(sample_x))]
    layers = getattr(model, "layers", [])
    has_res = getattr(model, "has_residuals", [False] * len(layers))
    act = getattr(model, "act", nn.LeakyReLU(0.1))
    last_idx = len(layers) - 1
    for idx, layer in enumerate(layers):
        row_max = layer.weight.abs().amax(dim=1)
        dead += int((row_max < 1e-6).sum().item())
        out = layer(h)
        if idx < last_idx:
            out = act(out)
            if has_res[idx]:
                out = out + h
            std = out.std(dim=0)
            dead += int((std < 1e-6).sum().item())
        h = out
    return dead


def run_two_stage_qat(
    model: nn.Module,
    train_loader: DataLoader,
    val_x: torch.Tensor,
    val_targets: tuple[torch.Tensor, ...],
    loss_fn: Callable[[torch.Tensor, tuple[torch.Tensor, ...]], torch.Tensor],
    eval_acc_fn: Callable[[torch.Tensor, tuple[torch.Tensor, ...]], float],
    epochs: int,
    lr: float,
    checkpoint_path: Path,
    device: torch.device,
    name: str = "Model",
    fp32_epochs: int | None = None,
    qat_epochs: int | None = None,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 0,
    qat_lr: float | None = None,
) -> StageMetrics:
    """Run Stage A (FP32 warmup) then Stage B (INT8 QAT)."""
    stage_a_epochs = fp32_epochs if fp32_epochs is not None else max(1, int(round(epochs * 0.65)))
    stage_b_epochs = qat_epochs if qat_epochs is not None else max(1, epochs - stage_a_epochs)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Stage A: FP32 Warmup
    if hasattr(model, "set_qat_enabled"):
        model.set_qat_enabled(False)
    opt_a = build_decoupled_adamw(model, lr=lr, weight_decay=weight_decay)
    if warmup_epochs > 0 and stage_a_epochs > warmup_epochs:
        warm = torch.optim.lr_scheduler.LinearLR(
            opt_a, start_factor=1.0 / warmup_epochs, total_iters=warmup_epochs
        )
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_a, T_max=stage_a_epochs - warmup_epochs
        )
        sched_a = torch.optim.lr_scheduler.SequentialLR(
            opt_a, schedulers=[warm, cos], milestones=[warmup_epochs]
        )
    else:
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=stage_a_epochs)

    best_fp32_acc = -1.0
    for ep in range(stage_a_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            bx = batch[0].to(device, non_blocking=True)
            targets = tuple(t.to(device, non_blocking=True) for t in batch[1:])
            opt_a.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), targets)
            loss.backward()
            opt_a.step()
            total_loss += float(loss.item())
        sched_a.step()

        model.eval()
        with torch.no_grad():
            val_out = model(val_x.to(device, non_blocking=True)).detach().cpu()
        acc = eval_acc_fn(val_out, val_targets)
        best_fp32_acc = max(best_fp32_acc, acc)
        if (ep + 1) % max(1, stage_a_epochs // 4) == 0 or ep == stage_a_epochs - 1:
            avg_l = total_loss / max(1, len(train_loader))
            print(f"[{name} Stage A FP32 {ep + 1}/{stage_a_epochs}] loss={avg_l:.4f} val_acc={acc:.4f}", flush=True)

    # Stage B: Per-Channel INT8 QAT Fine-Tuning
    if hasattr(model, "set_qat_enabled"):
        model.set_qat_enabled(True)
    stage_b_lr = qat_lr if qat_lr is not None else lr * 0.2
    opt_b = build_decoupled_adamw(model, lr=stage_b_lr, weight_decay=weight_decay)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=stage_b_epochs)

    best_qat_acc = -1.0
    for ep in range(stage_b_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            bx = batch[0].to(device, non_blocking=True)
            targets = tuple(t.to(device, non_blocking=True) for t in batch[1:])
            opt_b.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), targets)
            loss.backward()
            opt_b.step()
            total_loss += float(loss.item())
        sched_b.step()

        model.eval()
        with torch.no_grad():
            val_out = model(val_x.to(device, non_blocking=True)).detach().cpu()
        acc = eval_acc_fn(val_out, val_targets)
        if acc >= best_qat_acc:
            best_qat_acc = acc
            torch.save(model.state_dict(), checkpoint_path)
        if (ep + 1) % max(1, stage_b_epochs // 3) == 0 or ep == stage_b_epochs - 1:
            avg_l = total_loss / max(1, len(train_loader))
            print(f"[{name} Stage B QAT  {ep + 1}/{stage_b_epochs}] loss={avg_l:.4f} val_acc={acc:.4f}", flush=True)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    dead = count_dead_channels(model, val_x.to(device))
    if dead > 0:
        raise RuntimeError(f"{name} has {dead} dead channels after QAT training")
    return StageMetrics(
        fp32_val_acc=best_fp32_acc,
        qat_val_acc=best_qat_acc,
        dead_channels=dead,
        best_checkpoint=checkpoint_path,
    )
