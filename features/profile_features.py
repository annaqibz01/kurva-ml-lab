"""Canonical 64-feature Profile MLP schema and extractor matching Rust kurva-color."""

from __future__ import annotations

import math

import numpy as np

from features.corner_oklab import rgb_to_oklab_planes
from features.profile_diag import border_uniformity, clamp01, small_component_stats
from features.profile_grad import fill_gradient_and_halo
from features.profile_pass import fill_quantiles_and_grid

PROFILE_FEATURE_NAMES: tuple[str, ...] = (
    "oklab_unique_bins_4",
    "oklab_unique_bins_8",
    "oklab_unique_bins_16",
    "oklab_unique_bins_32",
    "l_p10",
    "l_p25",
    "l_p50",
    "l_p75",
    "l_p90",
    "a_p10",
    "a_p25",
    "a_p50",
    "a_p75",
    "a_p90",
    "b_p10",
    "b_p25",
    "b_p50",
    "b_p75",
    "b_p90",
    "flat_region_ratio",
    "jpeg_max_x_block_ratio",
    "jpeg_max_y_block_ratio",
    "jpeg_aligned_0_0_ratio",
    "jpeg_max_nonaligned_ratio",
    "jpeg_phase_contrast",
    "chroma_420_x_flat_frac",
    "chroma_420_y_flat_frac",
    "chroma_to_luma_edge_ratio",
    "chroma_bleeding_halo_score",
    "subblock_4x4_grid_ratio",
    "dct_ringing_osc_rate",
    "flat_laplacian_energy",
    "jpeg_chroma_block_ratio",
    "upscale_2x_repeat_score",
    "upscale_3x_repeat_score",
    "upscale_4x_repeat_score",
    "grad_hist_0",
    "grad_hist_1",
    "grad_hist_2",
    "grad_hist_3",
    "grad_hist_4",
    "grad_hist_5",
    "grad_hist_6",
    "grad_hist_7",
    "smooth_gradient_fraction",
    "ramp_linearity_score",
    "gradient_coherence",
    "thin_stroke_1px_density",
    "thin_stroke_2px_density",
    "edge_pixel_density",
    "sharp_step_edge_fraction",
    "dominant_orientation_anisotropy",
    "semi_transparent_ratio",
    "transparent_ratio",
    "aa_fringe_rgb_ratio",
    "dark_matte_halo_corr",
    "white_matte_halo_corr",
    "small_cc_count_norm",
    "small_cc_area_mean",
    "small_cc_aspect_mean",
    "cc_fill_ratio_mean",
    "border_bg_uniformity",
    "log_min_dim",
    "aspect_ratio_log",
)

assert len(PROFILE_FEATURE_NAMES) == 64


def extract_profile_features_64(image: np.ndarray) -> np.ndarray:
    """Extract 64 normalized [0.0, 1.0] image-level diagnostic features matching Rust."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("Expected HxWx3 or HxWx4 image")
    h, w = arr.shape[:2]
    feat = np.zeros(64, dtype=np.float32)
    if w < 3 or h < 3:
        return feat

    lab_l, lab_a, lab_b = rgb_to_oklab_planes(arr[..., :3])
    fill_quantiles_and_grid(lab_l, lab_a, lab_b, feat)
    fill_gradient_and_halo(lab_l, lab_a, lab_b, feat)

    px_count = w * h
    if arr.shape[2] == 4:
        if arr.dtype == np.uint8:
            a_u8 = arr[..., 3]
        elif arr[..., 3].max() <= 1.0:
            a_u8 = np.clip(np.round(arr[..., 3] * 255.0), 0, 255).astype(np.uint8)
        else:
            a_u8 = np.clip(np.round(arr[..., 3]), 0, 255).astype(np.uint8)
        semi = int(np.sum((a_u8 > 0) & (a_u8 < 255)))
        trans = int(np.sum(a_u8 == 0))
        feat[52] = clamp01((float(semi) / float(px_count)) * 4.0)
        feat[53] = clamp01(float(trans) / float(px_count))

    cc = small_component_stats(lab_l)
    feat[57:61] = cc
    feat[61] = clamp01(border_uniformity(lab_l, lab_a, lab_b))
    feat[62] = clamp01(math.log2(max(float(min(w, h)), 1.0)) / 12.0)
    feat[63] = clamp01(abs(math.log(float(w) / float(max(h, 1)))) / 3.0)
    return feat
