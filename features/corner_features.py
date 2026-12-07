"""Canonical 36-feature Corner MLP schema and NumPy extractor."""

from __future__ import annotations

from typing import Mapping

import numpy as np

HOP_WINDOWS = (1, 2, 3, 4, 6)

CORNER_FEATURE_NAMES: tuple[str, ...] = (
    "turn_angle_hop_1",
    "turn_angle_hop_2",
    "turn_angle_hop_3",
    "turn_angle_hop_4",
    "turn_angle_hop_6",
    "abs_turn_angle_hop_1",
    "abs_turn_angle_hop_2",
    "abs_turn_angle_hop_3",
    "abs_turn_angle_hop_4",
    "abs_turn_angle_hop_6",
    "chord_straightness_hop_1",
    "chord_straightness_hop_2",
    "chord_straightness_hop_3",
    "chord_straightness_hop_4",
    "chord_straightness_hop_6",
    "log_arm_ratio_hop_1",
    "log_arm_ratio_hop_2",
    "log_arm_ratio_hop_3",
    "log_arm_ratio_hop_4",
    "norm_prev_arm_hop_1",
    "norm_next_arm_hop_1",
    "norm_prev_arm_hop_2",
    "norm_next_arm_hop_2",
    "lat_dev_hop_2",
    "lat_dev_hop_4",
    "signed_area_hop_2",
    "signed_area_hop_4",
    "lr_asymmetry_hop_4",
    "aa_chamfer_len_ratio",
    "aa_chamfer_angle_split",
    "aa_chamfer_collinearity",
    "aa_chamfer_step_score",
    "oklab_grad_mag",
    "oklab_edge_width",
    "structure_tensor_coherence",
    "structure_tensor_anisotropy",
)

assert len(CORNER_FEATURE_NAMES) == 36


def _signed_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    dot = float(v1[0] * v2[0] + v1[1] * v2[1])
    return float(np.arctan2(cross, dot))


def _poly_arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def extract_corner_features_36(
    points: np.ndarray,
    vertex_idx: int,
    closed: bool = True,
    local_image_stats: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Extract the canonical 36-element Corner feature vector for a contour vertex."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3:
        raise ValueError("Contour must have at least 3 points")

    def get_pt(offset: int) -> np.ndarray:
        idx = vertex_idx + offset
        if closed:
            return pts[idx % n]
        return pts[int(np.clip(idx, 0, n - 1))]

    def get_slice(start_off: int, end_off: int) -> np.ndarray:
        return np.stack([get_pt(o) for o in range(start_off, end_off + 1)], axis=0)

    seg_lens = np.linalg.norm(
        np.diff(np.vstack([pts, pts[:1]]) if closed else pts, axis=0), axis=1
    )
    median_seg = float(np.median(seg_lens)) if len(seg_lens) > 0 else 1.0
    median_seg = max(median_seg, 1e-6)

    p0 = get_pt(0)
    turn_angles = []
    abs_turns = []
    straightness = []
    log_arm_ratios = []

    for hop in HOP_WINDOWS:
        p_prev = get_pt(-hop)
        p_next = get_pt(hop)
        v_in = p0 - p_prev
        v_out = p_next - p0
        ang = _signed_angle(v_in, v_out)
        turn_angles.append(ang)
        abs_turns.append(abs(ang))

        arc = _poly_arc_length(get_slice(-hop, hop))
        chord = float(np.linalg.norm(p_next - p_prev))
        straightness.append(chord / max(arc, 1e-6))

        if hop <= 4:
            l_in = float(np.linalg.norm(v_in))
            l_out = float(np.linalg.norm(v_out))
            log_arm_ratios.append(float(np.log((l_out + 1e-6) / (l_in + 1e-6))))

    # Canonicalize sign so dominant turning direction is positive.
    if abs(turn_angles[1]) > 1e-6 and turn_angles[1] < 0.0:
        sign_flip = -1.0
    elif turn_angles[0] < 0.0:
        sign_flip = -1.0
    else:
        sign_flip = 1.0
    turn_angles = [a * sign_flip for a in turn_angles]

    norm_arms = []
    for hop in (1, 2):
        l_in = float(np.linalg.norm(p0 - get_pt(-hop)))
        l_out = float(np.linalg.norm(get_pt(hop) - p0))
        norm_arms.extend([l_in / median_seg, l_out / median_seg])

    lat_devs = []
    signed_areas = []
    for hop in (2, 4):
        p_prev = get_pt(-hop)
        p_next = get_pt(hop)
        chord_vec = p_next - p_prev
        chord_len = max(float(np.linalg.norm(chord_vec)), 1e-6)
        rel = p0 - p_prev
        signed_area = float(chord_vec[0] * rel[1] - chord_vec[1] * rel[0]) * 0.5 * sign_flip
        lat_dev = (2.0 * signed_area) / chord_len
        lat_devs.append(lat_dev / median_seg)
        signed_areas.append(signed_area / (median_seg * median_seg))

    left_arc = _poly_arc_length(get_slice(-4, 0))
    right_arc = _poly_arc_length(get_slice(0, 4))
    lr_asym = (right_arc - left_arc) / max(right_arc + left_arc, 1e-6)

    # Anti-aliasing chamfer signature at hop=1 around vertex.
    p_m1, p_p1, p_m2, p_p2 = get_pt(-1), get_pt(1), get_pt(-2), get_pt(2)
    l_m1 = float(np.linalg.norm(p0 - p_m1))
    l_p1 = float(np.linalg.norm(p_p1 - p0))
    chamfer_len_ratio = min(l_m1, l_p1) / median_seg
    ang_m1 = abs(_signed_angle(p_m1 - p_m2, p0 - p_m1))
    ang_p1 = abs(_signed_angle(p0 - p_m1, p_p1 - p0))
    chamfer_angle_split = min(ang_m1, ang_p1) / max(ang_m1 + ang_p1, 1e-6)
    collinearity = float(np.linalg.norm(p_p1 - p_m1)) / max(l_m1 + l_p1, 1e-6)
    step_score = float(np.exp(-abs(l_m1 - l_p1) / median_seg)) * (1.0 - collinearity)

    stats = local_image_stats or {}
    img_feats = [
        float(stats.get("oklab_grad_mag", 0.5)),
        float(stats.get("oklab_edge_width", 1.2)),
        float(stats.get("structure_tensor_coherence", 0.8)),
        float(stats.get("structure_tensor_anisotropy", 0.7)),
    ]

    vec = np.array(
        turn_angles
        + abs_turns
        + straightness
        + log_arm_ratios
        + norm_arms
        + lat_devs
        + signed_areas
        + [lr_asym, chamfer_len_ratio, chamfer_angle_split, collinearity, step_score]
        + img_feats,
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
