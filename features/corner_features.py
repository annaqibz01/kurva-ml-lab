"""Canonical 36-feature Corner MLP schema and NumPy extractor matching Rust kurva-poly."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from features.corner_oklab import extract_oklab_cues, sanitize_f32

_EPS_LEN = 1.0e-6

CORNER_FEATURE_NAMES: tuple[str, ...] = (
    "theta_1hop_m2",
    "theta_1hop_m1",
    "theta_1hop_0",
    "theta_1hop_p1",
    "theta_1hop_p2",
    "theta_2hop_m1",
    "theta_2hop_0",
    "theta_2hop_p1",
    "theta_3hop_m1",
    "theta_3hop_0",
    "theta_3hop_p1",
    "theta_4hop_0",
    "theta_6hop_0",
    "straight_2hop",
    "straight_3hop_sym",
    "straight_4hop",
    "straight_6hop",
    "log_arm_ratio_1hop",
    "log_arm_ratio_2hop",
    "log_arm_ratio_4hop",
    "norm_arm_1hop",
    "norm_arm_2hop",
    "norm_arm_4hop",
    "max_lat_dev_2hop",
    "signed_area_2hop",
    "max_lat_dev_4hop",
    "signed_area_4hop",
    "lat_asym_2hop",
    "lat_asym_4hop",
    "chamfer_ratio",
    "bevel_theta_m1",
    "bevel_theta_p1",
    "bevel_sum",
    "oklab_grad_mag",
    "edge_transition_width",
    "structure_tensor_eig_ratio",
)

assert len(CORNER_FEATURE_NAMES) == 36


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


def _lateral_stats(pts: list[tuple[float, float]], sign: float) -> tuple[float, float]:
    n = len(pts)
    if n < 3:
        return 0.0, 0.0
    a, b = pts[0], pts[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    chord = math.hypot(dx, dy)
    if chord <= _EPS_LEN or not math.isfinite(chord):
        return 0.0, 0.0
    max_dev = 0.0
    area2 = 0.0
    for i in range(n):
        px, py = pts[i][0] - a[0], pts[i][1] - a[1]
        dev = abs(dx * py - dy * px) / chord
        if dev > max_dev:
            max_dev = dev
        if i + 1 < n:
            p1, p2 = pts[i], pts[i + 1]
            area2 += (p1[0] - a[0]) * (p2[1] - a[1]) - (p2[0] - a[0]) * (p1[1] - a[1])
    return (
        min(max(max_dev / (chord + _EPS_LEN), 0.0), 1.0),
        min(max(sign * area2 / (chord * chord + _EPS_LEN), -1.0), 1.0),
    )


def build_window_from_chain(
    points: np.ndarray, vertex_idx: int, closed: bool = True
) -> list[tuple[float, float]]:
    """Build a 9-vertex neighborhood v[-4..=+4] centered at points[vertex_idx]."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return [(0.0, 0.0)] * 9
    win: list[tuple[float, float]] = []
    for off in range(-4, 5):
        target = (vertex_idx + off) % n if closed else max(0, min(n - 1, vertex_idx + off))
        win.append((float(pts[target, 0]), float(pts[target, 1])))
    return win


def extract_corner_features_36(
    points: np.ndarray,
    vertex_idx: int,
    closed: bool = True,
    local_image_stats: Mapping[str, float] | None = None,
    oklab_planes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Extract the canonical 36-element Corner feature vector matching Rust extract_corner_36."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Contour must have at least 3 points")
    v = build_window_from_chain(pts, vertex_idx, closed=closed)

    t_raw = [
        _signed_turn(v[1], v[2], v[3]),
        _signed_turn(v[2], v[3], v[4]),
        _signed_turn(v[3], v[4], v[5]),
        _signed_turn(v[4], v[5], v[6]),
        _signed_turn(v[5], v[6], v[7]),
        _signed_turn(v[0], v[2], v[4]),
        _signed_turn(v[2], v[4], v[6]),
        _signed_turn(v[4], v[6], v[8]),
        _signed_turn(v[0], v[3], v[6]),
        _signed_turn(v[1], v[4], v[7]),
        _signed_turn(v[2], v[5], v[8]),
        _signed_turn(v[0], v[4], v[8]),
        _signed_turn_vecs(v[3][0] - v[0][0], v[3][1] - v[0][1], v[8][0] - v[5][0], v[8][1] - v[5][1]),
    ]
    ref_t = next((t for t in (t_raw[2], t_raw[6], t_raw[9], t_raw[1]) if abs(t) > 1.0e-6), 1.0)
    sign = 1.0 if ref_t >= 0.0 else -1.0

    feat = np.zeros(36, dtype=np.float32)
    for i, t in enumerate(t_raw):
        feat[i] = sanitize_f32((sign * t) / math.pi, -1.0, 1.0)

    feat[13] = sanitize_f32(_seg_len(v[3], v[5]) / (_poly_len(v[3:6]) + _EPS_LEN), 0.0, 1.0)
    s3_l = _seg_len(v[1], v[4]) / (_poly_len(v[1:5]) + _EPS_LEN)
    s3_r = _seg_len(v[4], v[7]) / (_poly_len(v[4:8]) + _EPS_LEN)
    feat[14] = sanitize_f32(0.5 * (s3_l + s3_r), 0.0, 1.0)
    feat[15] = sanitize_f32(_seg_len(v[2], v[6]) / (_poly_len(v[2:7]) + _EPS_LEN), 0.0, 1.0)
    feat[16] = sanitize_f32(_seg_len(v[1], v[7]) / (_poly_len(v[1:8]) + _EPS_LEN), 0.0, 1.0)

    segs = [_seg_len(v[i], v[i + 1]) for i in range(8)]
    sorted_segs = sorted(segs)
    l_med = 0.5 * (sorted_segs[3] + sorted_segs[4])
    l_in1, l_out1 = segs[3], segs[4]
    l_in2, l_out2 = _seg_len(v[2], v[4]), _seg_len(v[4], v[6])
    l_in4, l_out4 = _seg_len(v[0], v[4]), _seg_len(v[4], v[8])
    feat[17] = sanitize_f32(math.tanh(math.log((l_in1 + _EPS_LEN) / (l_out1 + _EPS_LEN))), -1.0, 1.0)
    feat[18] = sanitize_f32(math.tanh(math.log((l_in2 + _EPS_LEN) / (l_out2 + _EPS_LEN))), -1.0, 1.0)
    feat[19] = sanitize_f32(math.tanh(math.log((l_in4 + _EPS_LEN) / (l_out4 + _EPS_LEN))), -1.0, 1.0)
    feat[20] = sanitize_f32((0.5 * (l_in1 + l_out1)) / (l_med + _EPS_LEN) * 0.25, 0.0, 1.0)
    feat[21] = sanitize_f32((0.5 * (l_in2 + l_out2)) / (2.0 * l_med + _EPS_LEN) * 0.25, 0.0, 1.0)
    feat[22] = sanitize_f32((0.5 * (l_in4 + l_out4)) / (4.0 * l_med + _EPS_LEN) * 0.25, 0.0, 1.0)

    dev2, area2 = _lateral_stats(v[2:7], sign)
    dev4, area4 = _lateral_stats(v, sign)
    feat[23] = sanitize_f32(dev2, 0.0, 1.0)
    feat[24] = sanitize_f32(area2, -1.0, 1.0)
    feat[25] = sanitize_f32(dev4, 0.0, 1.0)
    feat[26] = sanitize_f32(area4, -1.0, 1.0)

    dl2, _ = _lateral_stats([v[2], v[3], v[6]], sign)
    dr2, _ = _lateral_stats([v[2], v[5], v[6]], sign)
    feat[27] = sanitize_f32((dl2 - dr2) / (dl2 + dr2 + _EPS_LEN), -1.0, 1.0)
    dl4, _ = _lateral_stats([v[0], v[1], v[2], v[3], v[8]], sign)
    dr4, _ = _lateral_stats([v[0], v[5], v[6], v[7], v[8]], sign)
    feat[28] = sanitize_f32((dl4 - dr4) / (dl4 + dr4 + _EPS_LEN), -1.0, 1.0)

    feat[29] = sanitize_f32((l_in1 + l_out1) / (segs[2] + segs[5] + _EPS_LEN) * 0.5, 0.0, 1.0)
    feat[30] = sanitize_f32(abs(t_raw[1]) / math.pi, 0.0, 1.0)
    feat[31] = sanitize_f32(abs(t_raw[3]) / math.pi, 0.0, 1.0)
    feat[32] = np.float32(0.5) * (feat[30] + feat[31])

    if oklab_planes is not None:
        feat[33], feat[34], feat[35] = extract_oklab_cues(v[4][0], v[4][1], oklab_planes)
    elif local_image_stats is not None:
        feat[33] = sanitize_f32(float(local_image_stats.get("oklab_grad_mag", 0.0)), 0.0, 1.0)
        feat[34] = sanitize_f32(float(local_image_stats.get("edge_transition_width", 0.0)), 0.0, 1.0)
        feat[35] = sanitize_f32(float(local_image_stats.get("structure_tensor_eig_ratio", 0.0)), 0.0, 1.0)
    return feat
