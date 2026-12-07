"""Canonical 64-feature Profile MLP schema and NumPy extractor."""

from __future__ import annotations

import numpy as np

PROFILE_FEATURE_NAMES: tuple[str, ...] = (
    "oklab_unique_colors_q16",
    "oklab_unique_colors_q32",
    "oklab_unique_colors_q64",
    "oklab_entropy",
    "oklab_L_q10",
    "oklab_L_q25",
    "oklab_L_q50",
    "oklab_L_q75",
    "oklab_L_q90",
    "oklab_a_q10",
    "oklab_a_q50",
    "oklab_a_q90",
    "oklab_b_q10",
    "oklab_b_q50",
    "oklab_b_q90",
    "oklab_chroma_mean",
    "jpeg_block_grad_ratio_0",
    "jpeg_block_grad_ratio_1",
    "jpeg_block_grad_ratio_2",
    "jpeg_block_grad_ratio_3",
    "jpeg_block_grad_ratio_4",
    "jpeg_block_grad_ratio_5",
    "jpeg_block_grad_ratio_6",
    "jpeg_block_grad_ratio_7",
    "jpeg_block_energy_peak",
    "jpeg_block_phase_x",
    "jpeg_block_phase_y",
    "chroma_bleed_ratio",
    "chroma_luma_grad_ratio",
    "chroma_subsample_hf_ratio",
    "jpeg_ringing_score",
    "jpeg_flat_block_ratio",
    *[f"grad_hist_bin_{i}" for i in range(10)],
    "grad_mean",
    "grad_p95",
    "smooth_ramp_score",
    "thin_stroke_1px_density",
    "thin_stroke_2px_density",
    "edge_density",
    "alpha_semi_trans_ratio",
    "alpha_zero_ratio",
    "alpha_one_ratio",
    "alpha_entropy",
    "dark_halo_score",
    "white_halo_score",
    "edge_luma_dip",
    "edge_luma_spike",
    "edge_chroma_drop",
    "edge_band_width",
    "alpha_grad_corr",
    "matte_dark_conf",
    "matte_white_conf",
    "bg_luma_est",
    "fg_luma_est",
    "alpha_premul_mismatch",
)

assert len(PROFILE_FEATURE_NAMES) == 64


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_rgb_to_oklab(lin: np.ndarray) -> np.ndarray:
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ch = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, b_ch], axis=-1)


def _quantized_color_count(oklab_flat: np.ndarray, bins: int) -> float:
    q_l = np.clip((oklab_flat[:, 0] * bins).astype(np.int32), 0, bins - 1)
    q_a = np.clip(((oklab_flat[:, 1] + 0.4) / 0.8 * bins).astype(np.int32), 0, bins - 1)
    q_b = np.clip(((oklab_flat[:, 2] + 0.4) / 0.8 * bins).astype(np.int32), 0, bins - 1)
    packed = q_l * (bins * bins) + q_a * bins + q_b
    return float(len(np.unique(packed))) / float(max(len(packed), 1))


def extract_profile_features_64(image: np.ndarray) -> np.ndarray:
    """Extract the canonical 64-element Profile feature vector from an RGB or RGBA image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("Expected HxWx3 or HxWx4 image")
    if arr.max() > 1.0:
        arr = arr / 255.0
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    alpha = np.clip(arr[..., 3], 0.0, 1.0) if arr.shape[2] == 4 else np.ones(rgb.shape[:2], np.float32)

    oklab = _linear_rgb_to_oklab(_srgb_to_linear(rgb))
    L, a_ch, b_ch = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    flat = oklab.reshape(-1, 3)

    hist_l, _ = np.histogram(L, bins=32, range=(0.0, 1.0), density=False)
    probs = hist_l / max(hist_l.sum(), 1)
    probs_nz = probs[probs > 0]
    entropy = float(-np.sum(probs_nz * np.log2(probs_nz)))

    oklab_feats = [
        _quantized_color_count(flat, 16),
        _quantized_color_count(flat, 32),
        _quantized_color_count(flat, 64),
        entropy,
        *[float(np.quantile(L, q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90)],
        *[float(np.quantile(a_ch, q)) for q in (0.10, 0.50, 0.90)],
        *[float(np.quantile(b_ch, q)) for q in (0.10, 0.50, 0.90)],
        float(np.mean(np.hypot(a_ch, b_ch))),
    ]

    dx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    dy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    grad = np.hypot(dx, dy)

    phase_ratios = []
    for ph in range(8):
        b_mask = (np.arange(L.shape[1]) % 8) == ph
        b_grad = float(np.mean(dx[:, b_mask])) if np.any(b_mask) else 0.0
        i_grad = float(np.mean(dx[:, ~b_mask])) if np.any(~b_mask) else 1e-6
        phase_ratios.append(b_grad / max(i_grad, 1e-6))

    peak_phase_x = float(np.argmax(phase_ratios)) / 7.0
    col_peaks = [float(np.mean(dy[np.arange(L.shape[0]) % 8 == ph, :])) for ph in range(8)]
    peak_phase_y = float(np.argmax(col_peaks)) / 7.0

    chroma_grad = np.hypot(
        np.abs(np.diff(a_ch, axis=1, prepend=a_ch[:, :1])),
        np.abs(np.diff(b_ch, axis=1, prepend=b_ch[:, :1])),
    )
    chroma_bleed = float(np.mean(chroma_grad * (dx < 0.02))) / max(float(np.mean(chroma_grad)), 1e-6)
    chroma_luma_ratio = float(np.mean(chroma_grad)) / max(float(np.mean(grad)), 1e-6)
    chroma_hf = float(np.mean(np.abs(a_ch[:, 1::2] - a_ch[:, ::2]))) if L.shape[1] > 2 else 0.0
    ringing = float(np.mean((grad > 0.01) & (grad < 0.06)))
    flat_blocks = float(np.mean(grad < 0.005))

    jpeg_feats = phase_ratios + [
        max(phase_ratios),
        peak_phase_x,
        peak_phase_y,
        chroma_bleed,
        chroma_luma_ratio,
        chroma_hf,
        ringing,
        flat_blocks,
    ]

    ghist, _ = np.histogram(np.clip(grad, 0.0, 1.0), bins=10, range=(0.0, 1.0))
    ghist_norm = (ghist / max(float(ghist.sum()), 1.0)).tolist()
    smooth_ramp = float(np.mean((grad > 0.005) & (grad < 0.05)))
    thin_1px = float(np.mean((dx[:, 1:-1] > 0.08) & (dx[:, :-2] < 0.02) & (dx[:, 2:] < 0.02))) if L.shape[1] > 3 else 0.0
    thin_2px = float(np.mean((grad > 0.08) & (grad < 0.25)))
    edge_density = float(np.mean(grad > 0.08))
    grad_feats = ghist_norm + [float(np.mean(grad)), float(np.quantile(grad, 0.95)), smooth_ramp, thin_1px, thin_2px, edge_density]

    semi = (alpha > 0.01) & (alpha < 0.99)
    ahist, _ = np.histogram(alpha, bins=16, range=(0.0, 1.0))
    ap = ahist / max(ahist.sum(), 1)
    ap_nz = ap[ap > 0]
    a_ent = float(-np.sum(ap_nz * np.log2(ap_nz)))
    edge_mask = grad > 0.06
    dark_halo = float(np.mean(L[edge_mask] < 0.15)) if np.any(edge_mask) else 0.0
    white_halo = float(np.mean(L[edge_mask] > 0.88)) if np.any(edge_mask) else 0.0
    alpha_grad = np.hypot(np.diff(alpha, axis=1, prepend=alpha[:, :1]), np.diff(alpha, axis=0, prepend=alpha[:1, :]))
    alpha_feats = [
        float(np.mean(semi)),
        float(np.mean(alpha <= 0.01)),
        float(np.mean(alpha >= 0.99)),
        a_ent,
        dark_halo,
        white_halo,
        float(np.mean((L < 0.2) & semi)) if np.any(semi) else 0.0,
        float(np.mean((L > 0.85) & semi)) if np.any(semi) else 0.0,
        float(np.mean(np.hypot(a_ch, b_ch)[semi])) if np.any(semi) else 0.0,
        float(np.mean(semi)) * 4.0,
        float(np.corrcoef(grad.ravel(), alpha_grad.ravel())[0, 1]) if np.std(alpha_grad) > 1e-6 else 0.0,
        dark_halo * float(np.mean(semi) + 0.1),
        white_halo * float(np.mean(semi) + 0.1),
        float(np.mean(L[alpha <= 0.05])) if np.any(alpha <= 0.05) else 0.0,
        float(np.mean(L[alpha >= 0.95])) if np.any(alpha >= 0.95) else float(np.mean(L)),
        float(np.mean(np.abs(rgb.max(axis=2) - alpha) * semi)) if np.any(semi) else 0.0,
    ]

    vec = np.array(oklab_feats + jpeg_feats + grad_feats + alpha_feats, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
