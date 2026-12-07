"""CPU-first two-stage QAT training and KMLP v1 export entrypoint for Corner MLP."""

from __future__ import annotations

import argparse
from pathlib import Path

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
from train.calibrate import _softmax, optimize_temperature
from train.qat_trainer import run_two_stage_qat


def train_corner(
    epochs: int = 24,
    batch_size: int = 1024,
    num_samples: int = 4000,
    lr: float = 1e-3,
    threads: int | None = None,
    output_path: Path = Path("artifacts/corner_mlp.bin"),
    checkpoint_path: Path = Path("checkpoints/corner_best.pt"),
    data_path: Path | None = None,
    seed: int = 42,
) -> Path:
    """Train Corner MLP on CPU with two-stage QAT, calibration, and KMLP v1 export."""
    torch.manual_seed(seed)
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    device = torch.device("cpu")

    resolved_data = data_path
    if resolved_data is None and Path("data/processed/corner_dataset.npz").exists():
        resolved_data = Path("data/processed/corner_dataset.npz")

    if resolved_data is not None:
        loaded = np.load(resolved_data)
        x_all = loaded["features"].astype(np.float32)
        y_all = loaded["labels"].astype(np.int64)
    else:
        x_all, y_all = generate_corner_dataset(num_samples=num_samples, seed=seed)

    split = max(1, int(0.9 * len(x_all)))
    train_ds = TensorDataset(torch.from_numpy(x_all[:split]), torch.from_numpy(y_all[:split]))
    val_x = torch.from_numpy(x_all[split:])
    val_y = torch.from_numpy(y_all[split:])
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = build_corner_mlp(dropout=0.15, qat_enabled=False).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    def _loss_fn(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return criterion(out, targets[0])

    def _eval_acc(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> float:
        return float((out.argmax(dim=1) == targets[0]).float().mean().item())

    metrics = run_two_stage_qat(
        model=model,
        train_loader=loader,
        val_x=val_x,
        val_targets=(val_y,),
        loss_fn=_loss_fn,
        eval_acc_fn=_eval_acc,
        epochs=epochs,
        lr=lr,
        checkpoint_path=checkpoint_path,
        device=device,
        name="CornerMLP",
    )

    model.eval()
    with torch.no_grad():
        val_logits = model(val_x.to(device)).cpu().numpy()
    val_y_np = val_y.numpy()
    t_star, ece_after = optimize_temperature(val_logits, val_y_np)

    exported_path = export_kmlp_v1(
        path=output_path,
        model_kind=MODEL_KIND_CORNER,
        feature_schema_hash=compute_feature_schema_hash(CORNER_FEATURE_NAMES),
        layers=model.export_quantized_layers(),
        temperature=t_star,
    )
    int8_logits = run_kmlp_inference(read_kmlp_v1(exported_path), x_all[split:])
    int8_acc = float(np.mean(np.argmax(int8_logits, axis=1) == val_y_np))
    probs = _softmax(int8_logits / t_star)
    gated_mask = np.max(probs, axis=1) >= 0.70
    gated_acc = float(np.mean(np.argmax(probs[gated_mask], axis=1) == val_y_np[gated_mask])) if np.any(gated_mask) else int8_acc
    gated_cov = float(np.mean(gated_mask))

    print(
        f"Corner MLP exported to {exported_path} ({exported_path.stat().st_size} bytes) | "
        f"fp32_acc={metrics.fp32_val_acc:.4f} | int8_acc={int8_acc:.4f} | "
        f"gated_acc={gated_acc:.4f} (cov={gated_cov:.3f}) | T*={t_star:.4f} | "
        f"ECE={ece_after:.5f} | dead_channels={metrics.dead_channels}"
    )
    return exported_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Corner MLP on CPU and export KMLP v1.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-samples", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/corner_mlp.bin"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/corner_best.pt"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_corner(
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        lr=args.lr,
        threads=args.threads,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
