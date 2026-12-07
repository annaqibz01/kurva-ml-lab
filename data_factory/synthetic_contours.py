"""Procedural contour generators for Corner MLP training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CORNER_CLASS_NAMES = ("SingleCurve", "LineLine", "CurveLine", "InflectionAnchor")


@dataclass(frozen=True)
class ContourSample:
    """Labeled contour window with target vertex index."""

    points: np.ndarray
    vertex_idx: int
    label: int
    closed: bool = False


def _apply_jitter_and_chamfer(
    pts: np.ndarray,
    vertex_idx: int,
    rng: np.random.Generator,
    jitter_range: tuple[float, float] = (0.15, 0.40),
    chamfer_range: tuple[float, float] = (0.25, 0.65),
    add_chamfer: bool = False,
) -> tuple[np.ndarray, int]:
    jitter_sigma = float(rng.uniform(*jitter_range))
    noisy = pts + rng.normal(0.0, jitter_sigma, size=pts.shape)
    if not add_chamfer or vertex_idx <= 0 or vertex_idx >= len(noisy) - 1:
        return noisy, vertex_idx

    chamfer = float(rng.uniform(*chamfer_range))
    p_prev = noisy[vertex_idx - 1]
    p_curr = noisy[vertex_idx]
    p_next = noisy[vertex_idx + 1]
    v_in = p_prev - p_curr
    v_out = p_next - p_curr
    d_in = v_in / max(float(np.linalg.norm(v_in)), 1e-6)
    d_out = v_out / max(float(np.linalg.norm(v_out)), 1e-6)
    c1 = p_curr + d_in * chamfer
    c2 = p_curr + d_out * chamfer
    out = np.vstack([noisy[:vertex_idx], c1[None, :], c2[None, :], noisy[vertex_idx + 1 :]])
    return out, vertex_idx


def generate_contour_sample(
    label: int,
    rng: np.random.Generator,
    num_half_pts: int = 8,
) -> ContourSample:
    """Generate a procedural contour sample for one of the 4 Corner classes."""
    seg_len = float(rng.uniform(1.5, 6.0))
    t_vals = np.arange(-num_half_pts, num_half_pts + 1, dtype=np.float64)
    vertex_idx = num_half_pts

    if label == 0:  # SingleCurve: smooth quadratic/cubic arc
        curvature = float(rng.uniform(0.04, 0.18)) * rng.choice([-1.0, 1.0])
        x = t_vals * seg_len
        y = 0.5 * curvature * (x**2) / max(seg_len, 1.0)
        pts = np.stack([x, y], axis=1)
        add_chamfer = False
    elif label == 1:  # LineLine: sharp corner between two straight segments
        angle = float(rng.uniform(0.45, 2.35)) * rng.choice([-1.0, 1.0])
        pts = np.zeros((len(t_vals), 2), dtype=np.float64)
        for i, t in enumerate(t_vals):
            if t <= 0:
                pts[i] = [t * seg_len, 0.0]
            else:
                pts[i] = [t * seg_len * np.cos(angle), t * seg_len * np.sin(angle)]
        add_chamfer = bool(rng.random() < 0.5)
    elif label == 2:  # CurveLine: smooth curve meeting straight line at vertex
        curvature = float(rng.uniform(0.06, 0.20)) * rng.choice([-1.0, 1.0])
        slope = float(rng.uniform(0.25, 1.2)) * rng.choice([-1.0, 1.0])
        pts = np.zeros((len(t_vals), 2), dtype=np.float64)
        for i, t in enumerate(t_vals):
            x = t * seg_len
            if t <= 0:
                pts[i] = [x, 0.5 * curvature * (x**2) / max(seg_len, 1.0)]
            else:
                pts[i] = [x, slope * x]
        add_chamfer = bool(rng.random() < 0.35)
    elif label == 3:  # InflectionAnchor: S-curve inflection point at vertex
        amp = float(rng.uniform(0.15, 0.55)) * seg_len
        freq = float(rng.uniform(0.18, 0.35))
        x = t_vals * seg_len
        y = amp * np.sin(freq * t_vals)
        pts = np.stack([x, y], axis=1)
        add_chamfer = False
    else:
        raise ValueError(f"Unsupported label {label}; expected 0..3")

    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts = pts @ rot.T
    pts, v_idx = _apply_jitter_and_chamfer(pts, vertex_idx, rng, add_chamfer=add_chamfer)
    return ContourSample(points=pts, vertex_idx=v_idx, label=label, closed=False)


def generate_corner_dataset(
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (features[N, 36], labels[N]) dataset."""
    from features.corner_features import extract_corner_features_36

    rng = np.random.default_rng(seed)
    features = np.zeros((num_samples, 36), dtype=np.float32)
    labels = np.zeros((num_samples,), dtype=np.int64)
    for i in range(num_samples):
        lbl = i % 4
        sample = generate_contour_sample(lbl, rng)
        features[i] = extract_corner_features_36(sample.points, sample.vertex_idx, closed=sample.closed)
        labels[i] = lbl
    perm = rng.permutation(num_samples)
    return features[perm], labels[perm]
