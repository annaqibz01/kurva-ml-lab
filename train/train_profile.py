"""CPU-first two-stage QAT multi-task training and KMLP v1 export for Profile MLP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_factory.profile_canvases import generate_profile_sample
from export.kmlp_exporter import (
    MODEL_KIND_PROFILE,
    compute_feature_schema_hash,
    export_kmlp_v1,
    read_kmlp_v1,
    run_kmlp_inference,
)
from features.profile_features import PROFILE_FEATURE_NAMES, extract_profile_features_64
from models.qat_mlp import build_profile_mlp
from train.calibrate import optimize_temperature
from train.qat_trainer import run_two_stage_qat


def _generate_synthetic_profile_dataset(
    num_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = np.zeros((num_samples, 64), dtype=np.float32)
    labels = np.zeros((num_samples,), dtype=np.int64)
    q_doms = np.zeros((num_samples,), dtype=np.float32)
    lambdas = np.zeros((num_samples,), dtype=np.float32)
    for i in range(num_samples):
        cls = i % 4
        img, q_dom, mvc_lam = generate_profile_sample(cls, rng, [], [])
        features[i] = extract_profile_features_64(img)
        labels[i] = cls
        q_doms[i] = q_dom
        lambdas[i] = mvc_lam
    perm = rng.permutation(num_samples)
    return features[perm], labels[perm], q_doms[perm], lambdas[perm]


def train_profile(
    epochs: int = 30,
    batch_size: int = 512,
    num_samples: int = 1200,
    lr: float = 1e-3,
    threads: int | None = None,
    output_path: Path = Path("artifacts/profile_mlp.bin"),
    checkpoint_path: Path = Path("checkpoints/profile_best.pt"),
    data_path: Path | None = None,
    seed: int = 42,
) -> Path:
    """Train Profile MLP on CPU with two-stage QAT, multi-task regression, and KMLP export."""
    torch.manual_seed(seed)
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    device = torch.device("cpu")

    resolved_data = data_path
    if resolved_data is None and Path("data/processed/profile_dataset.npz").exists():
        resolved_data = Path("data/processed/profile_dataset.npz")

    if resolved_data is not None:
        loaded = np.load(resolved_data)
        x_all = loaded["features"].astype(np.float32)
        y_all = loaded["labels"].astype(np.int64)
        q_all = loaded["q_dom"].astype(np.float32) if "q_dom" in loaded else np.ones(len(y_all), dtype=np.float32)
        lam_all = loaded["mvc_lambda"].astype(np.float32) if "mvc_lambda" in loaded else np.full(len(y_all), 0.25, dtype=np.float32)
    else:
        x_all, y_all, q_all, lam_all = _generate_synthetic_profile_dataset(num_samples=num_samples, seed=seed)

    split = max(1, int(0.9 * len(x_all)))
    train_ds = TensorDataset(
        torch.from_numpy(x_all[:split]),
        torch.from_numpy(y_all[:split]),
        torch.from_numpy(q_all[:split]),
        torch.from_numpy(lam_all[:split]),
    )
    val_x = torch.from_numpy(x_all[split:])
    val_y = torch.from_numpy(y_all[split:])
    val_q = torch.from_numpy(q_all[split:])
    val_lam = torch.from_numpy(lam_all[split:])
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = build_profile_mlp(dropout=0.15, qat_enabled=False).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)
    huber_fn = nn.SmoothL1Loss(beta=0.1)

    def _loss_fn(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> torch.Tensor:
        y_cls, y_q, y_lam = targets
        ce = ce_loss_fn(out[:, :4], y_cls)
        q_loss = huber_fn(out[:, 4], y_q)
        lam_loss = huber_fn(out[:, 5], y_lam)
        return ce + 1.5 * q_loss + 0.5 * lam_loss

    def _eval_acc(out: torch.Tensor, targets: tuple[torch.Tensor, ...]) -> float:
        return float((out[:, :4].argmax(dim=1) == targets[0]).float().mean().item())

    metrics = run_two_stage_qat(
        model=model,
        train_loader=loader,
        val_x=val_x,
        val_targets=(val_y, val_q, val_lam),
        loss_fn=_loss_fn,
        eval_acc_fn=_eval_acc,
        epochs=epochs,
        lr=lr,
        checkpoint_path=checkpoint_path,
        device=device,
        name="ProfileMLP",
    )

    model.eval()
    with torch.no_grad():
        val_out = model(val_x.to(device)).cpu().numpy()
    val_y_np = val_y.numpy()
    t_star, ece_after = optimize_temperature(val_out[:, :4], val_y_np)

    exported_path = export_kmlp_v1(
        path=output_path,
        model_kind=MODEL_KIND_PROFILE,
        feature_schema_hash=compute_feature_schema_hash(PROFILE_FEATURE_NAMES),
        layers=model.export_quantized_layers(),
        temperature=t_star,
    )
    int8_out = run_kmlp_inference(read_kmlp_v1(exported_path), x_all[split:])
    int8_acc = float(np.mean(np.argmax(int8_out[:, :4], axis=1) == val_y_np))
    q_mae = float(np.mean(np.abs(np.clip(int8_out[:, 4], 0.0, 1.0) - q_all[split:])))
    lam_mae = float(np.mean(np.abs(np.clip(int8_out[:, 5], 0.0, 10.0) - lam_all[split:])))

    print(
        f"Profile MLP exported to {exported_path} ({exported_path.stat().st_size} bytes) | "
        f"fp32_acc={metrics.fp32_val_acc:.4f} | int8_acc={int8_acc:.4f} | "
        f"q_dom_mae={q_mae:.4f} | lam_mae={lam_mae:.4f} | T*={t_star:.4f} | "
        f"ECE={ece_after:.5f} | dead_channels={metrics.dead_channels}"
    )
    return exported_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Profile MLP on CPU and export KMLP v1.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/profile_mlp.bin"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/profile_best.pt"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_profile(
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
