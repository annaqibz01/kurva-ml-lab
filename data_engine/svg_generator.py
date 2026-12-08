"""Parametric synthetic SVG generator and analytical 11-channel field ground truth."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from kurva_core.color.spaces import preprocess_dual_space
from kurva_core.fields.schema import (
    FIELD_DTYPE,
    FIELD_NUM_CHANNELS,
    UDF_TRUNCATION_PX,
    FieldTensorSpec,
)
from PIL import Image
from resvg_py import svg_to_bytes

STRATA: tuple[str, ...] = (
    "geometric_logo",
    "fine_stroke_type",
    "gradient_shadow",
    "acute_junction",
    "open_centerline",
)


@dataclass(frozen=True, slots=True)
class SyntheticSample:
    """Generated SVG scene with clean sRGB image, 11-ch fp16 GT, and metadata."""

    svg_text: str
    clean_srgb: np.ndarray
    gt_tensor: np.ndarray
    metadata: dict[str, Any]


def _rand_hex(rng: np.random.Generator, dark: bool = False) -> str:
    low, high = (20, 120) if dark else (40, 235)
    r, g, b = rng.integers(low, high, size=3)
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def _build_scene(
    stratum: str, size: int, rng: np.random.Generator
) -> tuple[list[str], np.ndarray, list[tuple[float, float]], list[tuple[float, float]], bool]:
    """Return SVG body elements, (N, 4) segments, junctions, endpoints, thin_flag."""
    elems: list[str] = []
    segs: list[tuple[float, float, float, float]] = []
    junctions: list[tuple[float, float]] = []
    endpoints: list[tuple[float, float]] = []
    thin_flag = False
    s = float(size)

    def add_poly(pts: list[tuple[float, float]], fill: str, stroke: str, sw: float) -> None:
        d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " Z"
        elems.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw:.2f}" stroke-linejoin="miter"/>'
        )
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            segs.append((x0, y0, x1, y1))
            junctions.append((x0, y0))

    if stratum == "geometric_logo":
        n_sides = int(rng.integers(3, 7))
        cx, cy = s * rng.uniform(0.35, 0.65), s * rng.uniform(0.35, 0.65)
        rad = s * rng.uniform(0.20, 0.34)
        rot = rng.uniform(0, math.pi)
        pts = [
            (cx + rad * math.cos(rot + 2 * math.pi * k / n_sides),
             cy + rad * math.sin(rot + 2 * math.pi * k / n_sides))
            for k in range(n_sides)
        ]
        add_poly(pts, _rand_hex(rng), _rand_hex(rng, dark=True), float(rng.uniform(2.0, 4.0)))
    elif stratum == "fine_stroke_type":
        thin_flag = True
        sw = float(rng.uniform(1.0, 2.0))
        col = _rand_hex(rng, dark=True)
        for _ in range(3):
            x0, y0 = s * rng.uniform(0.15, 0.85), s * rng.uniform(0.15, 0.85)
            x1, y1 = s * rng.uniform(0.15, 0.85), s * rng.uniform(0.15, 0.85)
            cx0, cy0 = (x0 + x1) * 0.5 + rng.uniform(-0.15, 0.15) * s, (y0 + y1) * 0.5
            elems.append(
                f'<path d="M {x0:.2f},{y0:.2f} Q {cx0:.2f},{cy0:.2f} {x1:.2f},{y1:.2f}" '
                f'fill="none" stroke="{col}" stroke-width="{sw:.2f}" stroke-linecap="round"/>'
            )
            segs.extend([(x0, y0, cx0, cy0), (cx0, cy0, x1, y1)])
            endpoints.extend([(x0, y0), (x1, y1)])
    elif stratum == "gradient_shadow":
        c1, c2 = _rand_hex(rng), _rand_hex(rng)
        elems.append(
            f'<defs><linearGradient id="g0" x1="0%" y1="0%" x2="100%" y2="100%">'
            f'<stop offset="0%" stop-color="{c1}" stop-opacity="0.95"/>'
            f'<stop offset="100%" stop-color="{c2}" stop-opacity="0.35"/>'
            f"</linearGradient></defs>"
        )
        x, y = s * rng.uniform(0.15, 0.3), s * rng.uniform(0.15, 0.3)
        w, h = s * rng.uniform(0.4, 0.55), s * rng.uniform(0.4, 0.55)
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        add_poly(pts, "url(#g0)", _rand_hex(rng, dark=True), 2.0)
    elif stratum == "acute_junction":
        thin_flag = True
        cx, cy = s * 0.5, s * 0.5
        base = rng.uniform(0, math.pi)
        ang_deg = float(rng.uniform(15.0, 165.0))
        angles = [base, base + math.radians(ang_deg), base + math.pi + 0.3]
        col = _rand_hex(rng, dark=True)
        for ang in angles:
            x1, y1 = cx + 0.35 * s * math.cos(ang), cy + 0.35 * s * math.sin(ang)
            elems.append(
                f'<line x1="{cx:.2f}" y1="{cy:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
                f'stroke="{col}" stroke-width="1.6" stroke-linecap="butt"/>'
            )
            segs.append((cx, cy, x1, y1))
            endpoints.append((x1, y1))
        junctions.append((cx, cy))
    else:  # open_centerline
        thin_flag = True
        sw = float(rng.uniform(1.2, 2.2))
        col = _rand_hex(rng, dark=True)
        pts = [
            (s * rng.uniform(0.15, 0.85), s * rng.uniform(0.15, 0.85))
            for _ in range(4)
        ]
        d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        elems.append(
            f'<path d="{d}" fill="none" stroke="{col}" '
            f'stroke-width="{sw:.2f}" stroke-linecap="round"/>'
        )
        for i in range(len(pts) - 1):
            segs.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
        endpoints.extend([pts[0], pts[-1]])
        junctions.extend(pts[1:-1])

    seg_arr = np.asarray(segs, dtype=np.float32) if segs else np.zeros((1, 4), dtype=np.float32)
    return elems, seg_arr, junctions, endpoints, thin_flag


def _compute_gt_tensor(
    size: int,
    segs: np.ndarray,
    junctions: list[tuple[float, float]],
    endpoints: list[tuple[float, float]],
    thin_flag: bool,
) -> np.ndarray:
    """Compute analytical (size, size, 11) float16 ground-truth tensor."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    px = xx[..., None]
    py = yy[..., None]
    x0, y0, x1, y1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx, dy = x1 - x0, y1 - y0
    len_sq = np.maximum(dx * dx + dy * dy, 1e-6)
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / len_sq, 0.0, 1.0)
    proj_x = x0 + t * dx
    proj_y = y0 + t * dy
    dists = np.hypot(px - proj_x, py - proj_y)

    nearest_idx = np.argmin(dists, axis=-1)
    min_dist = np.take_along_axis(dists, nearest_idx[..., None], axis=-1)[..., 0]
    udf = np.clip(min_dist, 0.0, UDF_TRUNCATION_PX)

    seg_angles = np.arctan2(dy, dx)
    theta = seg_angles[nearest_idx]
    u = np.exp(1j * theta.astype(np.float64))
    v = np.exp(1j * (theta.astype(np.float64) + math.pi * 0.5))
    c0 = -(u * u * v * v)
    c2 = -(u * u + v * v)

    alpha_edge = np.exp(-0.5 * (udf / 1.2) ** 2)
    prob_c0 = np.where(udf < 2.0, np.exp(-0.5 * (udf / 1.0) ** 2), 0.0)

    def gaussian_blobs(pts: list[tuple[float, float]], sigma: float = 1.5) -> np.ndarray:
        out = np.zeros((size, size), dtype=np.float32)
        for jx, jy in pts:
            d2 = (xx - jx) ** 2 + (yy - jy) ** 2
            out = np.maximum(out, np.exp(-0.5 * d2 / (sigma * sigma)))
        return out

    prob_junc = gaussian_blobs(junctions)
    prob_end = gaussian_blobs(endpoints)
    usm = np.where(udf < (1.2 if thin_flag else 0.8), 1.0, 0.0).astype(np.float32)
    sigma_pos = 0.25 + 0.75 * (1.0 - alpha_edge)

    gt = np.stack(
        [
            udf,
            c0.real.astype(np.float32),
            c0.imag.astype(np.float32),
            c2.real.astype(np.float32),
            c2.imag.astype(np.float32),
            prob_c0,
            prob_junc,
            prob_end,
            usm,
            alpha_edge,
            sigma_pos,
        ],
        axis=-1,
    ).astype(FIELD_DTYPE)
    assert gt.shape == (size, size, FIELD_NUM_CHANNELS)
    FieldTensorSpec(height=size, width=size).validate(gt)
    return gt


def generate_stratified_sample(seed: int, size: int = 256) -> SyntheticSample:
    """Synthesize a stratified SVG sample, rasterize sRGB, and compute 11-ch fp16 GT."""
    rng = np.random.default_rng(seed)
    stratum = STRATA[seed % len(STRATA)]
    bg_color = "#ffffff" if rng.random() > 0.2 else "#f4f6f8"
    elems, segs, junctions, endpoints, thin_flag = _build_scene(stratum, size, rng)
    svg_text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}">'
        f'<rect width="100%" height="100%" fill="{bg_color}"/>'
        + "".join(elems)
        + "</svg>"
    )
    png_bytes = svg_to_bytes(svg_string=svg_text, width=size, height=size)
    clean_srgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
    _ = preprocess_dual_space(clean_srgb)
    gt_tensor = _compute_gt_tensor(size, segs, junctions, endpoints, thin_flag)
    metadata = {"seed": int(seed), "stratum": stratum, "size": int(size)}
    return SyntheticSample(
        svg_text=svg_text,
        clean_srgb=clean_srgb,
        gt_tensor=gt_tensor,
        metadata=metadata,
    )
