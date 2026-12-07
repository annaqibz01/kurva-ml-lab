"""CPU-first training and KMLP v1 export entrypoint for Profile MLP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_factory.degradations import apply_fbcnn_double_jpeg, synthesize_matte_alpha_halo
from export.kmlp_exporter import MODEL_KIND_PROFILE, compute_feature_schema_hash, export_kmlp_v1
from features.profile_features import PROFILE_FEATURE_NAMES, extract_profile_features_64
from models.qat_mlp import build_profile_mlp
from train.calibrate import optimize_temperature


def _generate_synthetic_profile_dataset(num_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = np.zeros((num_samples, 64), dtype=np.float32)
    labels = np.zeros((num_samples,), dtype=np.int64)
    for i in range(num_samples):
        cls = i % 6
        img = np.zeros((32, 32, 3), dtype=np.float32)
        if cls == 0:  # Flat vector blocks
            img[:16, :] = rng.uniform(0.1, 0.9, size=(1, 1, 3))
            img[16:, :] = rng.uniform(0.1, 0.9, size=(1, 1, 3))
        elif cls == 1:  # Smooth gradient ramp
            ramp = np.linspace(0.1, 0.9, 32, dtype=np.float32)[None, :, None]
            img = np.broadcast_to(ramp, (32, 32, 3)).copy()
        elif cls == 2:  # Double-JPEG degraded
            img[:16, :] = [0.85, 0.2, 0.2]
            img[16:, :] = [0.2, 0.2, 0.85]
            img, _ = apply_fbcnn_double_jpeg(img, rng)
        elif cls == 3:  # Alpha haloed shape
            img[:, :16] = [0.9, 0.7, 0.2]
            alpha = np.zeros((32, 32), dtype=np.float32)
            alpha[:, :15] = 1.0
            alpha[:, 15] = 0.5
            img = synthesize_matte_alpha_halo(img, alpha, matte_mode="white")
        elif cls == 4:  # Thin 1px/2px strokes
            img[:, :] = 0.95
            img[:, 10] = [0.1, 0.1, 0.1]
            img[15:17, :] = [0.1, 0.1, 0.1]
        else:  # Noisy natural texture
            img = np.clip(rng.normal(0.5, 0.18, size=(32, 32, 3)), 0.0, 1.0).astype(np.float32)
        features[i] = extract_profile_features_64(img)
        labels[i] = cls
    perm = rng.permutation(num_samples)
    return features[perm], labels[perm]


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith("bias")]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("bias")]
    return torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=lr,
    )


def train_profile(
    epochs: int = 12,
    qat_start_epoch: int = 4,
    batch_size: int = 64,
    num_samples: int = 1200,
    lr: float = 1e-3,
    threads: int | None = None,
    output_path: Path = Path("artifacts/profile_mlp.bin"),
    data_path: Path | None = None,
    seed: int = 42,
) -> Path:
    """Train Profile MLP on CPU with QAT fine-tuning, temperature scaling, and KMLP export."""
    torch.manual_seed(seed)
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    device = torch.device("cpu")

    if data_path is not None:
        loaded = np.load(data_path)
        x_all, y_all = loaded["features"].astype(np.float32), loaded["labels"].astype(np.int64)
    else:
        x_all, y_all = _generate_synthetic_profile_dataset(num_samples=num_samples, seed=seed)

    split = max(1, int(0.8 * len(x_all)))
    train_ds = TensorDataset(torch.from_numpy(x_all[:split]), torch.from_numpy(y_all[:split]))
    val_x, val_y = torch.from_numpy(x_all[split:]), y_all[split:]
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = build_profile_mlp(dropout=0.2, qat_enabled=False).to(device)
    optimizer = _build_optimizer(model, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    for epoch in range(epochs):
        if epoch == qat_start_epoch:
            model.set_qat_enabled(True)
        model.train()
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx.to(device)), by.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(val_x.to(device)).cpu().numpy()
    t_star, ece_after = optimize_temperature(val_logits, val_y)
    acc = float(np.mean(np.argmax(val_logits, axis=1) == val_y))

    exported_path = export_kmlp_v1(
        path=output_path,
        model_kind=MODEL_KIND_PROFILE,
        feature_schema_hash=compute_feature_schema_hash(PROFILE_FEATURE_NAMES),
        layers=model.export_quantized_layers(),
        temperature=t_star,
    )
    print(f"Profile MLP exported to {exported_path} | val_acc={acc:.4f} | T*={t_star:.4f} | ECE={ece_after:.4f}")
    return exported_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Profile MLP on CPU and export KMLP v1.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--qat-start-epoch", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/profile_mlp.bin"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_profile(
        epochs=args.epochs,
        qat_start_epoch=args.qat_start_epoch,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        lr=args.lr,
        threads=args.threads,
        output_path=args.output,
        data_path=args.data,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
