"""Oklab SoA conversion and local corner visual cue extractor matching Rust kurva-poly."""

from __future__ import annotations

import math

import numpy as np


def sanitize_f32(val: float, lo: float, hi: float) -> np.float32:
    """Clamp finite scalar to [lo, hi] as float32, returning 0.0 for non-finite values."""
    if not math.isfinite(val):
        return np.float32(0.0)
    f = float(np.float32(val))
    if f < lo:
        return np.float32(lo)
    if f > hi:
        return np.float32(hi)
    return np.float32(f)


def rgb_to_oklab_planes(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert HxWx3 RGB (uint8 or [0,1] float) to planar float32 (L, a, b) Oklab arrays."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr

    v = arr_u8.astype(np.float32) / np.float32(255.0)
    lin = np.where(
        v <= np.float32(0.04045),
        v / np.float32(12.92),
        ((v + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    ).astype(np.float32)

    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_cone = np.cbrt(
        np.float32(0.41222147) * r + np.float32(0.53633255) * g + np.float32(0.05144599) * b
    )
    m_cone = np.cbrt(
        np.float32(0.2119035) * r + np.float32(0.6806995) * g + np.float32(0.10739696) * b
    )
    s_cone = np.cbrt(
        np.float32(0.08830246) * r + np.float32(0.28171884) * g + np.float32(0.6299787) * b
    )

    lab_l = (
        np.float32(0.21045426) * l_cone
        + np.float32(0.7936178) * m_cone
        - np.float32(0.004072047) * s_cone
    ).astype(np.float32)
    lab_a = (
        np.float32(1.9779985) * l_cone
        - np.float32(2.4285922) * m_cone
        + np.float32(0.4505937) * s_cone
    ).astype(np.float32)
    lab_b = (
        np.float32(0.025904037) * l_cone
        + np.float32(0.78277177) * m_cone
        - np.float32(0.80867577) * s_cone
    ).astype(np.float32)
    return lab_l, lab_a, lab_b


def _sample_oklab_bilinear(
    lab_l: np.ndarray,
    lab_a: np.ndarray,
    lab_b: np.ndarray,
    x: float,
    y: float,
) -> tuple[float, float, float]:
    h, w = lab_l.shape
    cx = min(max(x, 0.5), max(float(w) - 0.5, 0.5))
    cy = min(max(y, 0.5), max(float(h) - 0.5, 0.5))
    x0 = int(min(max(math.floor(cx - 0.5), 0.0), float(w - 1)))
    y0 = int(min(max(math.floor(cy - 0.5), 0.0), float(h - 1)))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx = min(max(cx - 0.5 - float(x0), 0.0), 1.0)
    ty = min(max(cy - 0.5 - float(y0), 0.0), 1.0)
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    sl = (
        w00 * float(lab_l[y0, x0])
        + w10 * float(lab_l[y0, x1])
        + w01 * float(lab_l[y1, x0])
        + w11 * float(lab_l[y1, x1])
    )
    sa = (
        w00 * float(lab_a[y0, x0])
        + w10 * float(lab_a[y0, x1])
        + w01 * float(lab_a[y1, x0])
        + w11 * float(lab_a[y1, x1])
    )
    sb = (
        w00 * float(lab_b[y0, x0])
        + w10 * float(lab_b[y0, x1])
        + w01 * float(lab_b[y1, x0])
        + w11 * float(lab_b[y1, x1])
    )
    return sl, sa, sb


def extract_oklab_cues(
    px: float,
    py: float,
    oklab_planes: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.float32, np.float32, np.float32]:
    """Extract (oklab_grad_mag, edge_transition_width, structure_tensor_eig_ratio)."""
    if oklab_planes is None:
        return np.float32(0.0), np.float32(0.0), np.float32(0.0)
    lab_l, lab_a, lab_b = oklab_planes
    h, w = lab_l.shape
    if w < 5 or h < 5 or not math.isfinite(px) or not math.isfinite(py):
        return np.float32(0.0), np.float32(0.0), np.float32(0.0)

    ix = int(math.floor(min(max(px, 2.0), float(w - 3))))
    iy = int(math.floor(min(max(py, 2.0), float(h - 3))))
    jxx = jyy = jxy = 0.0
    c_gx = c_gy = c_mag = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = iy + dy, ix + dx
            gx = 0.5 * float(lab_l[yy, xx + 1] - lab_l[yy, xx - 1])
            gy = 0.5 * float(lab_l[yy + 1, xx] - lab_l[yy - 1, xx])
            gxa = 0.5 * float(lab_a[yy, xx + 1] - lab_a[yy, xx - 1])
            gya = 0.5 * float(lab_a[yy + 1, xx] - lab_a[yy - 1, xx])
            gxb = 0.5 * float(lab_b[yy, xx + 1] - lab_b[yy, xx - 1])
            gyb = 0.5 * float(lab_b[yy + 1, xx] - lab_b[yy - 1, xx])
            jxx += gx * gx + gxa * gxa + gxb * gxb
            jyy += gy * gy + gya * gya + gyb * gyb
            jxy += gx * gy + gxa * gya + gxb * gyb
            if dx == 0 and dy == 0:
                c_gx = gx
                c_gy = gy
                c_mag = math.sqrt(gx * gx + gy * gy + gxa * gxa + gya * gya + gxb * gxb + gyb * gyb)

    tr = jxx + jyy
    disc = math.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    lam1 = 0.5 * (tr + disc)
    lam2 = max(0.5 * (tr - disc), 0.0)
    eig_ratio = lam2 / (lam1 + 1.0e-6)

    g_len = math.hypot(c_gx, c_gy)
    ux, uy = (c_gx / g_len, c_gy / g_len) if g_len > 1.0e-6 else (1.0, 0.0)
    c_lo = _sample_oklab_bilinear(lab_l, lab_a, lab_b, px - 3.0 * ux, py - 3.0 * uy)
    c_hi = _sample_oklab_bilinear(lab_l, lab_a, lab_b, px + 3.0 * ux, py + 3.0 * uy)
    d0, d1, d2 = c_hi[0] - c_lo[0], c_hi[1] - c_lo[1], c_hi[2] - c_lo[2]
    dir_sq = d0 * d0 + d1 * d1 + d2 * d2
    width_norm = 0.0
    if dir_sq > 1.0e-5:
        t10: float | None = None
        t90: float | None = None
        for step in range(13):
            t = -3.0 + 0.5 * float(step)
            s = _sample_oklab_bilinear(lab_l, lab_a, lab_b, px + t * ux, py + t * uy)
            proj = ((s[0] - c_lo[0]) * d0 + (s[1] - c_lo[1]) * d1 + (s[2] - c_lo[2]) * d2) / dir_sq
            if t10 is None and proj >= 0.10:
                t10 = t
            if proj <= 0.90:
                t90 = t
        if t10 is not None and t90 is not None:
            width_norm = min(max(abs(t90 - t10) / 6.0, 0.0), 1.0)

    return (
        sanitize_f32(c_mag / 0.5, 0.0, 1.0),
        sanitize_f32(width_norm, 0.0, 1.0),
        sanitize_f32(eig_ratio, 0.0, 1.0),
    )
