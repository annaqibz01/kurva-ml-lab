"""Parallel multi-core dataset factory for 1M Corner and 100K Profile datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time

import numpy as np

from data_factory.font_contours import extract_font_corner_samples
from data_factory.profile_canvases import generate_profile_sample
from data_factory.svg_corpus import extract_svg_corner_samples
from data_factory.synthetic_contours import ContourSample, generate_contour_sample
from features.corner_features import extract_corner_features_48
from features.profile_features import extract_profile_features_64


def _discover_assets(raw_dir: Path) -> tuple[list[Path], list[Path]]:
    fonts = sorted(list((raw_dir / "fonts").glob("*.ttf")) + list((raw_dir / "fonts").glob("*.otf")))
    svgs = sorted((raw_dir / "svgs").glob("*.svg"))
    return fonts, svgs


def _corner_worker(args: tuple[int, int, int, list[Path], list[Path]]) -> tuple[np.ndarray, np.ndarray]:
    worker_id, count, seed, font_paths, svg_paths = args
    rng = np.random.default_rng(seed + worker_id * 10007)

    real_pool: dict[int, list[ContourSample]] = {0: [], 1: [], 2: [], 3: []}
    for fp in font_paths:
        for s in extract_font_corner_samples(fp, rng, max_samples=24):
            real_pool[s.label].append(s)
    for sp in svg_paths:
        for s in extract_svg_corner_samples(sp, rng, max_samples=12):
            real_pool[s.label].append(s)

    feats = np.zeros((count, 48), dtype=np.float32)
    labels = np.zeros((count,), dtype=np.int64)
    for i in range(count):
        lbl = i % 4
        pool = real_pool[lbl]
        if pool and rng.random() < 0.20:
            base = pool[int(rng.integers(0, len(pool)))]
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            c, s_ang = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s_ang], [s_ang, c]])
            scale = float(rng.uniform(0.75, 1.45))
            pts = (base.points * scale) @ rot.T + rng.normal(0.0, 0.08, size=base.points.shape)
            v_idx, closed = base.vertex_idx, base.closed
        else:
            sample = generate_contour_sample(lbl, rng)
            pts, v_idx, closed = sample.points, sample.vertex_idx, sample.closed

        local_stats = None
        if rng.random() < 0.50:
            local_stats = {
                "oklab_grad_mag": float(rng.uniform(0.05, 0.95)),
                "edge_transition_width": float(rng.uniform(0.05, 0.75)),
                "structure_tensor_eig_ratio": float(rng.uniform(0.10, 0.95)),
            }
        feats[i] = extract_corner_features_48(pts, v_idx, closed=closed, local_image_stats=local_stats)
        labels[i] = lbl
    return feats, labels


def _profile_worker(
    args: tuple[int, int, int, list[Path], list[Path]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    worker_id, count, seed, font_paths, svg_paths = args
    rng = np.random.default_rng(seed + worker_id * 20011)

    feats = np.zeros((count, 64), dtype=np.float32)
    labels = np.zeros((count,), dtype=np.int64)
    q_doms = np.zeros((count,), dtype=np.float32)
    lambdas = np.zeros((count,), dtype=np.float32)

    for i in range(count):
        cls_idx = i % 4
        img, q_dom, mvc_lam = generate_profile_sample(cls_idx, rng, font_paths, svg_paths)
        feats[i] = extract_profile_features_64(img)
        labels[i] = cls_idx
        q_doms[i] = q_dom
        lambdas[i] = mvc_lam
    return feats, labels, q_doms, lambdas


def build_corner_dataset(
    out_path: Path,
    num_samples: int,
    raw_dir: Path,
    workers: int,
    seed: int = 42,
) -> Path:
    """Build and save Corner dataset (.npz) using ProcessPoolExecutor."""
    t0 = time.perf_counter()
    fonts, svgs = _discover_assets(raw_dir)
    n_workers = max(1, workers)
    chunk_size = max(1, (num_samples + n_workers - 1) // n_workers)
    tasks = []
    remaining = num_samples
    for wid in range(n_workers):
        cnt = min(chunk_size, remaining)
        if cnt <= 0:
            break
        remaining -= cnt
        f_slice = fonts[wid::n_workers] if fonts else []
        s_slice = svgs[wid::n_workers] if svgs else []
        tasks.append((wid, cnt, seed, f_slice, s_slice))

    feat_parts, lbl_parts = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for f_p, l_p in pool.map(_corner_worker, tasks):
            feat_parts.append(f_p)
            lbl_parts.append(l_p)

    features = np.concatenate(feat_parts, axis=0)
    labels = np.concatenate(lbl_parts, axis=0)
    perm = np.random.default_rng(seed).permutation(len(features))
    features = features[perm]
    labels = labels[perm]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, features=features, labels=labels)
    elapsed = time.perf_counter() - t0
    print(f"Built Corner dataset {out_path}: shape={features.shape}, elapsed={elapsed:.1f}s")
    return out_path


def build_profile_dataset(
    out_path: Path,
    num_samples: int,
    raw_dir: Path,
    workers: int,
    seed: int = 42,
) -> Path:
    """Build and save Profile dataset (.npz) using ProcessPoolExecutor."""
    t0 = time.perf_counter()
    fonts, svgs = _discover_assets(raw_dir)
    n_workers = max(1, workers)
    chunk_size = max(1, (num_samples + n_workers - 1) // n_workers)
    tasks = []
    remaining = num_samples
    for wid in range(n_workers):
        cnt = min(chunk_size, remaining)
        if cnt <= 0:
            break
        remaining -= cnt
        tasks.append((wid, cnt, seed, fonts, svgs))

    feat_parts, lbl_parts, q_parts, lam_parts = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_profile_worker, t) for t in tasks]
        for fut in as_completed(futures):
            f_p, l_p, q_p, lam_p = fut.result()
            feat_parts.append(f_p)
            lbl_parts.append(l_p)
            q_parts.append(q_p)
            lam_parts.append(lam_p)

    features = np.concatenate(feat_parts, axis=0)
    labels = np.concatenate(lbl_parts, axis=0)
    q_dom = np.concatenate(q_parts, axis=0)
    mvc_lambda = np.concatenate(lam_parts, axis=0)
    perm = np.random.default_rng(seed).permutation(len(features))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        features=features[perm],
        labels=labels[perm],
        q_dom=q_dom[perm],
        mvc_lambda=mvc_lambda[perm],
    )
    elapsed = time.perf_counter() - t0
    print(f"Built Profile dataset {out_path}: shape={features.shape}, elapsed={elapsed:.1f}s")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 1.5M Corner and 100K Profile datasets.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--corner-samples", type=int, default=1_500_000)
    parser.add_argument("--profile-samples", type=int, default=100_000)
    parser.add_argument("--skip-corner", action="store_true")
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.corner_samples > 0 and not args.skip_corner:
        build_corner_dataset(
            args.out_dir / "corner_dataset.npz",
            num_samples=args.corner_samples,
            raw_dir=args.raw_dir,
            workers=args.workers,
            seed=args.seed,
        )
    if args.profile_samples > 0 and not args.skip_profile:
        build_profile_dataset(
            args.out_dir / "profile_dataset.npz",
            num_samples=args.profile_samples,
            raw_dir=args.raw_dir,
            workers=args.workers,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
