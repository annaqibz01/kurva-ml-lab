"""Procedural contour generators for Corner MLP training (covering Rust test & real edge cases)."""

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
    """Generate a procedural 17-vertex contour sample for one of the 4 Corner classes."""
    seg_len = float(rng.uniform(1.5, 8.0))
    t_vals = np.arange(-num_half_pts, num_half_pts + 1, dtype=np.float64)
    vertex_idx = num_half_pts
    sign = 1.0 if rng.random() < 0.5 else -1.0
    mode = float(rng.random())
    add_chamfer = False
    jitter_range = (0.15, 0.40)

    if label == 0:  # SingleCurve: circle arc, parabola, or shallow pixel-staircase arc
        if mode < 0.45:  # Circular arc matching Rust test regime (r in [12, 90])
            r = float(rng.uniform(12.0, 90.0))
            step = sign * float(rng.uniform(0.08, 0.34))
            a = t_vals * step
            pts = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
            jitter_range = (0.0, 0.0) if rng.random() < 0.25 else (0.0, 0.12)
        elif mode < 0.75:  # Shallow 1-px pixel staircase arc
            r = float(rng.uniform(18.0, 65.0))
            step = sign * float(rng.uniform(0.08, 0.22))
            a = t_vals * step
            pts = np.round(np.stack([r * np.cos(a), r * np.sin(a)], axis=1))
            jitter_range = (0.0, 0.08)
        else:  # Parabolic arc
            curvature = float(rng.uniform(0.04, 0.18)) * sign
            x = t_vals * seg_len
            y = 0.5 * curvature * (x**2) / max(seg_len, 1.0)
            pts = np.stack([x, y], axis=1)
    elif label == 1:  # LineLine: acute/right/obtuse sharp corner (15..155 deg)
        angle = sign * float(rng.uniform(np.deg2rad(15.0), np.deg2rad(155.0)))
        pts = np.zeros((len(t_vals), 2), dtype=np.float64)
        s1 = float(rng.uniform(2.5, 12.0))
        s2 = float(rng.uniform(2.5, 12.0))
        c_a, s_a = np.cos(angle), np.sin(angle)
        for i, t in enumerate(t_vals):
            if t <= 0:
                pts[i] = [t * s1, 0.0]
            else:
                pts[i] = [t * s2 * c_a, t * s2 * s_a]
        add_chamfer = mode < 0.45
        jitter_range = (0.0, 0.25) if add_chamfer else (0.0, 0.10)
    elif label == 2:  # CurveLine: same-sign & opposite-sign (D, B, P, crescent)
        if mode < 0.50:  # Rust test regime: circle arc meeting angled line
            r = float(rng.uniform(15.0, 80.0))
            step = sign * float(rng.uniform(0.09, 0.32))
            ang = np.pi * 0.5 * sign + sign * float(rng.uniform(0.25, 1.0))
            c_a, s_a = np.cos(ang), np.sin(ang)
            pts = np.zeros((len(t_vals), 2), dtype=np.float64)
            for i, t in enumerate(t_vals):
                if t <= 0:
                    a = t * step
                    pts[i] = [r * np.cos(a), r * np.sin(a)]
                else:
                    pts[i] = [r + t * 10.0 * c_a, t * 10.0 * s_a]
            jitter_range = (0.0, 0.0) if rng.random() < 0.25 else (0.0, 0.12)
        else:  # Parabolic curve + straight line (same-sign or opposite-sign)
            curvature = float(rng.uniform(0.06, 0.22)) * sign
            slope_sign = sign if mode < 0.75 else -sign
            slope = float(rng.uniform(0.25, 1.35)) * slope_sign
            pts = np.zeros((len(t_vals), 2), dtype=np.float64)
            for i, t in enumerate(t_vals):
                x = t * seg_len
                if t <= 0:
                    pts[i] = [x, 0.5 * curvature * (x**2) / max(seg_len, 1.0)]
                else:
                    pts[i] = [x, slope * x]
            add_chamfer = bool(rng.random() < 0.30)
    elif label == 3:  # InflectionAnchor: cubic t^3 or S-curve sine transition
        if mode < 0.60:
            t = t_vals * float(rng.uniform(0.15, 0.38))
            pts = np.stack([t * float(rng.uniform(16.0, 32.0)), sign * float(rng.uniform(6.0, 15.0)) * (t**3)], axis=1)
            jitter_range = (0.0, 0.0) if rng.random() < 0.35 else (0.0, 0.12)
        else:
            amp = float(rng.uniform(0.18, 0.55)) * seg_len * sign
            freq = float(rng.uniform(0.18, 0.35))
            x = t_vals * seg_len
            pts = np.stack([x, amp * np.sin(freq * t_vals)], axis=1)
            jitter_range = (0.0, 0.30)
    else:
        raise ValueError(f"Unsupported label {label}; expected 0..3")

    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts = pts @ rot.T
    pts, v_idx = _apply_jitter_and_chamfer(pts, vertex_idx, rng, jitter_range=jitter_range, add_chamfer=add_chamfer)
    return ContourSample(points=pts, vertex_idx=v_idx, label=label, closed=False)


def generate_corner_dataset(
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (features[N, 48], labels[N]) dataset."""
    from features.corner_features import extract_corner_features_48

    rng = np.random.default_rng(seed)
    features = np.zeros((num_samples, 48), dtype=np.float32)
    labels = np.zeros((num_samples,), dtype=np.int64)
    for i in range(num_samples):
        lbl = i % 4
        sample = generate_contour_sample(lbl, rng)
        local_stats = None
        if rng.random() < 0.5:
            local_stats = {
                "oklab_grad_mag": float(rng.uniform(0.05, 0.95)),
                "edge_transition_width": float(rng.uniform(0.05, 0.75)),
                "structure_tensor_eig_ratio": float(rng.uniform(0.1, 0.95)),
            }
        features[i] = extract_corner_features_48(
            sample.points, sample.vertex_idx, closed=sample.closed, local_image_stats=local_stats
        )
        labels[i] = lbl
    perm = rng.permutation(num_samples)
    return features[perm], labels[perm]
