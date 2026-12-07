"""Canonical 48-feature 17-vertex Corner MLP schema and NumPy extractor matching Rust kurva-poly."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from features.corner_oklab import extract_oklab_cues, sanitize_f32

_EPS_LEN = 1.0e-6

CORNER_FEATURE_NAMES: tuple[str, ...] = (
    "turn_1hop_m7",
    "turn_1hop_m6",
    "turn_1hop_m5",
    "turn_1hop_m4",
    "turn_1hop_m3",
    "turn_1hop_m2",
    "turn_1hop_m1",
    "turn_1hop_0",
    "turn_1hop_p1",
    "turn_1hop_p2",
    "turn_1hop_p3",
    "turn_1hop_p4",
    "turn_1hop_p5",
    "turn_1hop_p6",
    "turn_1hop_p7",
    "turn_2hop_m6",
    "turn_2hop_m5",
    "turn_2hop_m4",
    "turn_2hop_m3",
    "turn_2hop_m2",
    "turn_2hop_m1",
    "turn_2hop_0",
    "turn_2hop_p1",
    "turn_2hop_p2",
    "turn_2hop_p3",
    "turn_2hop_p4",
    "turn_2hop_p5",
    "turn_2hop_p6",
    "turn_4hop_m3",
    "turn_4hop_m2",
    "turn_4hop_m1",
    "turn_4hop_0",
    "turn_4hop_p1",
    "turn_4hop_p2",
    "turn_4hop_p3",
    "turn_8hop_0",
    "arm_ratio_4hop",
    "arm_ratio_8hop",
    "straight_left_4hop",
    "straight_right_4hop",
    "straight_left_8hop",
    "straight_right_8hop",
    "lat_dev_2hop",
    "lat_dev_4hop",
    "chamfer_ratio",
    "oklab_grad_mag",
    "oklab_edge_width",
    "oklab_tensor_ratio",
)

assert len(CORNER_FEATURE_NAMES) == 48


def _seg_len(a: tuple[float, float], b: tuple[float, float]) -> float:
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    return d if math.isfinite(d) else 0.0


def _signed_turn_vecs(ux: float, uy: float, vx: float, vy: float) -> float:
    lu = math.hypot(ux, uy)
    lv = math.hypot(vx, vy)
    if lu <= 1.0e-9 or lv <= 1.0e-9 or not math.isfinite(lu) or not math.isfinite(lv):
        return 0.0
    return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)


def _signed_turn(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return _signed_turn_vecs(b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1])


def _poly_len(pts: list[tuple[float, float]]) -> float:
    return sum(_seg_len(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _signed_lat_dev(
    a: tuple[float, float],
    b: tuple[float, float],
    p: tuple[float, float],
    s: float,
    l_norm: float,
) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    chord = math.hypot(dx, dy)
    cross = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
    return s * (cross / (chord + _EPS_LEN)) / l_norm


def _compute_chamfer_ratio(v: list[tuple[float, float]]) -> float:
    pm3, pm1, p0, pp1, pp3 = v[5], v[7], v[8], v[9], v[11]
    d1x, d1y = pm1[0] - pm3[0], pm1[1] - pm3[1]
    d2x, d2y = pp1[0] - pp3[0], pp1[1] - pp3[1]
    det = d1x * d2y - d1y * d2x
    if abs(det) < 1.0e-5 or not math.isfinite(det):
        return 0.0
    bx, by = pp1[0] - pm1[0], pp1[1] - pm1[1]
    t = (bx * d2y - by * d2x) / det
    ix, iy = pm1[0] + t * d1x, pm1[1] + t * d1y
    dist = math.hypot(ix - p0[0], iy - p0[1])
    denom = _seg_len(pp1, pm1) + _EPS_LEN
    return min(max(dist / denom, 0.0), 4.0)


def build_window_from_chain(
    points: np.ndarray, vertex_idx: int, closed: bool = True
) -> list[tuple[float, float]]:
    """Build a 17-vertex neighborhood P[-8..=+8] centered at points[vertex_idx]."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return [(0.0, 0.0)] * 17
    win: list[tuple[float, float]] = []
    for off in range(-8, 9):
        target = (vertex_idx + off) % n if closed else max(0, min(n - 1, vertex_idx + off))
        win.append((float(pts[target, 0]), float(pts[target, 1])))
    return win


def extract_corner_features_48(
    points: np.ndarray,
    vertex_idx: int,
    closed: bool = True,
    local_image_stats: Mapping[str, float] | None = None,
    oklab_planes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Extract the canonical 48-element Corner feature vector matching Rust extract_corner_48."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Contour must have at least 3 points")
    v = build_window_from_chain(pts, vertex_idx, closed=closed)

    theta_0 = _signed_turn(v[7], v[8], v[9])
    s = 1.0 if theta_0 >= 0.0 else -1.0
    l_norm = (1.0 / 8.0) * _poly_len(v[4:13]) + _EPS_LEN

    feat = np.zeros(48, dtype=np.float32)
    for i, k in enumerate(range(1, 16)):
        feat[i] = sanitize_f32((s * _signed_turn(v[k - 1], v[k], v[k + 1])) / math.pi, -1.0, 1.0)
    for i, k in enumerate(range(2, 15)):
        feat[15 + i] = sanitize_f32((s * _signed_turn(v[k - 2], v[k], v[k + 2])) / math.pi, -1.0, 1.0)
    for i, k in enumerate(range(5, 12)):
        feat[28 + i] = sanitize_f32((s * _signed_turn(v[k - 4], v[k], v[k + 4])) / math.pi, -1.0, 1.0)
    feat[35] = sanitize_f32((s * _signed_turn(v[0], v[8], v[16])) / math.pi, -1.0, 1.0)

    d_m4 = _seg_len(v[8], v[4])
    d_p4 = _seg_len(v[12], v[8])
    d_m8 = _seg_len(v[8], v[0])
    d_p8 = _seg_len(v[16], v[8])
    feat[36] = sanitize_f32(d_m4 / (d_p4 + d_m4 + _EPS_LEN), 0.0, 1.0)
    feat[37] = sanitize_f32(d_m8 / (d_p8 + d_m8 + _EPS_LEN), 0.0, 1.0)

    feat[38] = sanitize_f32(d_m4 / (_poly_len(v[4:9]) + _EPS_LEN), 0.0, 1.0)
    feat[39] = sanitize_f32(d_p4 / (_poly_len(v[8:13]) + _EPS_LEN), 0.0, 1.0)
    feat[40] = sanitize_f32(d_m8 / (_poly_len(v[0:9]) + _EPS_LEN), 0.0, 1.0)
    feat[41] = sanitize_f32(d_p8 / (_poly_len(v[8:17]) + _EPS_LEN), 0.0, 1.0)

    feat[42] = sanitize_f32(_signed_lat_dev(v[6], v[10], v[8], s, l_norm), -8.0, 8.0)
    feat[43] = sanitize_f32(_signed_lat_dev(v[4], v[12], v[8], s, l_norm), -8.0, 8.0)
    feat[44] = sanitize_f32(_compute_chamfer_ratio(v), 0.0, 4.0)

    if oklab_planes is not None:
        feat[45], feat[46], feat[47] = extract_oklab_cues(v[8][0], v[8][1], oklab_planes)
    elif local_image_stats is not None:
        feat[45] = sanitize_f32(float(local_image_stats.get("oklab_grad_mag", 0.0)), 0.0, 1.0)
        feat[46] = sanitize_f32(float(local_image_stats.get("edge_transition_width", 0.0)), 0.0, 1.0)
        feat[47] = sanitize_f32(float(local_image_stats.get("structure_tensor_eig_ratio", 0.0)), 0.0, 1.0)
    return feat
