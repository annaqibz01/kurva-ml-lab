"""Gradient histogram, ramp linearity, thin-stroke, and halo pass matching Rust."""

from __future__ import annotations

import math

import numpy as np

from features.profile_diag import clamp01


def _ok_dist(
    l1: np.ndarray, a1: np.ndarray, b1: np.ndarray,
    l2: np.ndarray, a2: np.ndarray, b2: np.ndarray,
) -> np.ndarray:
    dl = l1 - l2
    da = a1 - a2
    db = b1 - b2
    return np.sqrt(dl * dl + da * da + db * db)


def fill_gradient_and_halo(
    lab_l: np.ndarray, lab_a: np.ndarray, lab_b: np.ndarray, feat: np.ndarray
) -> None:
    """Populate gradient histogram, ramp, thin-stroke, and halo features."""
    h, w = lab_l.shape
    l_c = lab_l[1:-1, 1:-1]
    l_l, l_r = lab_l[1:-1, :-2], lab_l[1:-1, 2:]
    l_u, l_d = lab_l[:-2, 1:-1], lab_l[2:, 1:-1]
    a_c, a_l, a_r = lab_a[1:-1, 1:-1], lab_a[1:-1, :-2], lab_a[1:-1, 2:]
    a_u, a_d = lab_a[:-2, 1:-1], lab_a[2:, 1:-1]
    b_c, b_l, b_r = lab_b[1:-1, 1:-1], lab_b[1:-1, :-2], lab_b[1:-1, 2:]
    b_u, b_d = lab_b[:-2, 1:-1], lab_b[2:, 1:-1]

    gx_l = np.float32(0.5) * (l_r - l_l)
    gy_l = np.float32(0.5) * (l_d - l_u)
    g_l = np.hypot(gx_l, gy_l)
    g_c = np.hypot(
        np.float32(0.5) * np.hypot(a_r - a_l, b_r - b_l),
        np.float32(0.5) * np.hypot(a_d - a_u, b_d - b_u),
    )
    g_tot = np.hypot(g_l, g_c)

    gxx_all = float(np.sum(gx_l * gx_l, dtype=np.float64))
    gyy_all = float(np.sum(gy_l * gy_l, dtype=np.float64))
    gxy_all = float(np.sum(gx_l * gy_l, dtype=np.float64))

    edges = np.array([0.004, 0.012, 0.025, 0.05, 0.10, 0.20, 0.35], dtype=np.float32)
    bins = np.digitize(g_tot.ravel(), edges, right=False)
    g_hist = np.bincount(bins, minlength=8)

    lap = np.abs(l_l + l_r - np.float32(2.0) * l_c) + np.abs(l_u + l_d - np.float32(2.0) * l_c)
    flat_n = int(np.sum(g_tot < np.float32(0.012)))
    smooth_mask = (g_tot > np.float32(0.002)) & (g_tot < np.float32(0.04))
    smooth_n = int(np.sum(smooth_mask))
    ramp_lin_n = int(np.sum(smooth_mask & ((lap / (g_l + np.float32(1.0e-4))) < np.float32(0.35))))

    edge_mask = g_l > np.float32(0.04)
    edge_n = int(np.sum(edge_mask))
    ring_s = float(np.sum((g_c / (g_l + np.float32(0.02)))[edge_mask], dtype=np.float64))
    bleed_s = float(np.sum((g_c / (g_tot + np.float32(1.0e-4)))[edge_mask], dtype=np.float64))

    jxx = (gx_l * gx_l)[edge_mask]
    jyy = (gy_l * gy_l)[edge_mask]
    jxy = (gx_l * gy_l)[edge_mask]
    coh_s = float(
        np.sum(np.sqrt((jxx - jyy) ** 2 + np.float32(4.0) * jxy * jxy) / (jxx + jyy + np.float32(1.0e-5)), dtype=np.float64)
    )
    sharp_n = int(np.sum(edge_mask & (lap < g_l * np.float32(0.8))))

    non_edge = ~edge_mask
    lap_s = float(np.sum(lap[non_edge], dtype=np.float64))
    lap_n = int(np.sum(non_edge))

    d1, d2 = l_c - l_l, l_r - l_c
    osc_n = int(
        np.sum((d1 * d2 < np.float32(-2.5e-5)) & (np.minimum(np.abs(d1), np.abs(d2)) > np.float32(0.004)) & (g_l <= np.float32(0.05)))
    )

    d_cl = _ok_dist(l_c, a_c, b_c, l_l, a_l, b_l)
    d_cr = _ok_dist(l_c, a_c, b_c, l_r, a_r, b_r)
    d_lr = _ok_dist(l_l, a_l, b_l, l_r, a_r, b_r)
    d_cu = _ok_dist(l_c, a_c, b_c, l_u, a_u, b_u)
    d_cd = _ok_dist(l_c, a_c, b_c, l_d, a_d, b_d)
    d_ud = _ok_dist(l_u, a_u, b_u, l_d, a_d, b_d)
    thin1_m = ((d_cl > np.float32(0.06)) & (d_cr > np.float32(0.06)) & (d_lr < np.float32(0.04))) | (
        (d_cu > np.float32(0.06)) & (d_cd > np.float32(0.06)) & (d_ud < np.float32(0.04))
    )
    thin1_n = int(np.sum(thin1_m))

    thin2_h = np.zeros_like(thin1_m, dtype=bool)
    if w > 3:
        d_r1_r2 = _ok_dist(
            lab_l[1:-1, 2:-1], lab_a[1:-1, 2:-1], lab_b[1:-1, 2:-1],
            lab_l[1:-1, 3:], lab_a[1:-1, 3:], lab_b[1:-1, 3:],
        )
        thin2_h[:, :-1] = (d_cl[:, :-1] > np.float32(0.06)) & (d_r1_r2 > np.float32(0.06)) & (d_cr[:, :-1] < np.float32(0.04))
    thin2_v = np.zeros_like(thin1_m, dtype=bool)
    if h > 3:
        d_d1_d2 = _ok_dist(
            lab_l[2:-1, 1:-1], lab_a[2:-1, 1:-1], lab_b[2:-1, 1:-1],
            lab_l[3:, 1:-1], lab_a[3:, 1:-1], lab_b[3:, 1:-1],
        )
        thin2_v[:-1, :] = (d_cu[:-1, :] > np.float32(0.06)) & (d_d1_d2 > np.float32(0.06)) & (d_cd[:-1, :] < np.float32(0.04))
    thin2_n = int(np.sum(thin2_h | thin2_v))

    min_lr, max_lr = np.minimum(l_l, l_r), np.maximum(l_l, l_r)
    fringe_n = int(np.sum((l_c > min_lr + np.float32(0.02)) & (l_c < max_lr - np.float32(0.02)) & ((max_lr - min_lr) > np.float32(0.12))))
    dark_halo = int(np.sum((l_c + np.float32(0.04) < min_lr) | (l_c + np.float32(0.04) < np.minimum(l_u, l_d))))
    white_halo = int(np.sum((l_c > max_lr + np.float32(0.04)) | (l_c > np.maximum(l_u, l_d) + np.float32(0.04))))

    int_px = float(max((w - 2) * (h - 2), 1))
    feat[19] = clamp01(float(flat_n) / int_px)
    feat[27] = clamp01((ring_s / float(max(edge_n, 1))) * 0.5)
    feat[28] = clamp01(bleed_s / float(max(edge_n, 1)))
    feat[30] = clamp01((float(osc_n) / float(max(edge_n, 1))) * 0.25)
    feat[31] = clamp01((lap_s / float(max(lap_n, 1))) * 20.0)
    for b in range(8):
        feat[36 + b] = clamp01(float(g_hist[b]) / int_px)
    feat[44] = clamp01(float(smooth_n) / int_px)
    feat[45] = clamp01(float(ramp_lin_n) / float(max(smooth_n, 1)))
    feat[46] = clamp01(coh_s / float(max(edge_n, 1)))
    feat[47] = clamp01((float(thin1_n) / int_px) * 4.0)
    feat[48] = clamp01((float(thin2_n) / int_px) * 4.0)
    feat[49] = clamp01(float(edge_n) / int_px)
    feat[50] = clamp01(float(sharp_n) / float(max(edge_n, 1)))
    feat[51] = clamp01(math.sqrt((gxx_all - gyy_all) ** 2 + 4.0 * gxy_all * gxy_all) / (gxx_all + gyy_all + 1.0e-5))
    feat[54] = clamp01((float(fringe_n) / int_px) * 4.0)
    feat[55] = clamp01((float(dark_halo) / int_px) * 4.0)
    feat[56] = clamp01((float(white_halo) / int_px) * 4.0)
