"""Three-stage QAT training, calibration, and KMLP v1 export entrypoint for Corner MLP."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_factory.synthetic_contours import generate_corner_dataset
from export.kmlp_exporter import (
    MODEL_KIND_CORNER,
    compute_feature_schema_hash,
    export_kmlp_v1,
    read_kmlp_v1,
    run_kmlp_inference,
)
from features.corner_features import CORNER_FEATURE_NAMES
from models.qat_mlp import build_corner_mlp
from train.calibrate import _softmax, compute_ece, optimize_temperature
from train.qat_trainer import run_two_stage_qat


def resolve_device(device_arg: str) -> torch.device:
    """Resolve training device from 'auto', 'cuda', or 'cpu'."""
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def train_corner(
    epochs: int | None = None,
    fp32_epochs: int = 35,
    qat_epochs: int = 15,
    batch_size: int = 1024,
    num_samples: int = 4000,
    lr: float = 2e-3,
    qat_lr: float = 2e-4,
    weight_decay: float = 1e-2,
    device_arg: str = "auto",
    threads: int | None = None,
    output_path: Path = Path("artifacts/corner_mlp.bin"),
    checkpoint_path: Path = Path("checkpoints/corner_best.pt"),
    data_path: Path | None = None,
    seed: int = 42,
) -> Path:
    """Train Corner MLP with 85/10/5 split, 3-stage QAT, calibration, and KMLP v1 export."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    device = resolve_device(device_arg)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Training CornerMLP on device={device} ({dev_name})", flush=True)

    if epochs is not None:
        fp32_epochs = max(1, int(round(epochs * 0.65)))
        qat_epochs = max(1, epochs - fp32_epochs)

    resolved_data = data_path
    if resolved_data is None and Path("data/processed/corner_dataset.npz").exists():
        resolved_data = Path("data/processed/corner_dataset.npz")

    if resolved_data is not None:
        loaded = np.load(resolved_data)
        x_all = loaded["features"].astype(np.float32)
        y_all = loaded["labels"].astype(np.int64)
    else:
        x_all, y_all = generate_corner_dataset(num_samples=num_samples, seed=seed)

    n_total = len(x_all)
    n_train = max(1, int(0.85 * n_total))
    n_val = max(1, int(0.10 * n_total))
    x_train, y_train = x_all[:n_train], y_all[:n_train]
    x_val, y_val = x_all[n_train : n_train + n_val], y_all[n_train : n_train + n_val]
    x_cal, y_cal = x_all[n_train + n_val :], y_all[n_train + n_val :]
    if len(x_cal) == 0:
        x_cal, y_cal = x_val, y_val

    mean = x_train.mean(axis=0).astype(np.float32)
    std = np.maximum(x_train.std(axis=0), 1e-6).astype(np.float32)
    inv_std = (1.0 / std).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_x_t = torch.from_numpy(x_val)
    val_y_t = torch.from_numpy(y_val)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))

    model = build_corner_mlp(dropout=0.10, qat_enabled=False).to(device)
    model.set_input_norm(mean, inv_std)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    def _loss_fn(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return criterion(out, targets[0])

    def _eval_acc(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> float:
        return float((out.argmax(dim=1) == targets[0]).float().mean().item())

    print(f"Corner dataset splits: train={len(x_train)}, val={len(x_val)}, calib={len(x_cal)}", flush=True)
    metrics = run_two_stage_qat(
        model=model,
        train_loader=loader,
        val_x=val_x_t,
        val_targets=(val_y_t,),
        loss_fn=_loss_fn,
        eval_acc_fn=_eval_acc,
        epochs=fp32_epochs + qat_epochs,
        lr=lr,
        checkpoint_path=checkpoint_path,
        device=device,
        name="CornerMLP",
        fp32_epochs=fp32_epochs,
        qat_epochs=qat_epochs,
        weight_decay=weight_decay,
        warmup_epochs=3,
        qat_lr=qat_lr,
    )

    model.eval()
    with torch.no_grad():
        cal_logits = model(torch.from_numpy(x_cal).to(device)).detach().cpu().numpy()
    t_star, ece_cal = optimize_temperature(cal_logits, y_cal)

    schema_hash = compute_feature_schema_hash(CORNER_FEATURE_NAMES)
    exported_path = export_kmlp_v1(
        path=output_path,
        model_kind=MODEL_KIND_CORNER,
        feature_schema_hash=schema_hash,
        layers=model.export_quantized_layers(),
        temperature=t_star,
    )
    int8_val_logits = run_kmlp_inference(read_kmlp_v1(exported_path), x_val)
    int8_acc = float(np.mean(np.argmax(int8_val_logits, axis=1) == y_val))
    probs = _softmax(int8_val_logits / t_star)
    ece_val = compute_ece(probs, y_val)
    gated_mask = np.max(probs, axis=1) >= 0.70
    gated_acc = (
        float(np.mean(np.argmax(probs[gated_mask], axis=1) == y_val[gated_mask]))
        if np.any(gated_mask)
        else int8_acc
    )
    gated_cov = float(np.mean(gated_mask))
    elapsed = time.perf_counter() - t0

    print(
        f"Corner MLP exported to {exported_path} ({exported_path.stat().st_size} bytes, "
        f"schema=0x{schema_hash:016x}) | fp32_acc={metrics.fp32_val_acc:.4f} | "
        f"int8_acc={int8_acc:.4f} | gated_acc={gated_acc:.4f} (cov={gated_cov:.3f}) | "
        f"T*={t_star:.4f} | ECE_cal={ece_cal:.5f} | ECE_val={ece_val:.5f} | "
        f"dead_channels={metrics.dead_channels} | wall_time={elapsed:.1f}s",
        flush=True,
    )
    return exported_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Corner MLP and export KMLP v1.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fp32-epochs", type=int, default=35)
    parser.add_argument("--qat-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-samples", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--qat-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--out", "--output", dest="output", type=Path, default=Path("artifacts/corner_mlp.bin"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/corner_best.pt"))
    parser.add_argument("--dataset", "--data", dest="data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_corner(
        epochs=args.epochs,
        fp32_epochs=args.fp32_epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        lr=args.lr,
        qat_lr=args.qat_lr,
        weight_decay=args.weight_decay,
        device_arg=args.device,
        threads=args.threads,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
