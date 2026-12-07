"""Multi-domain Profile canvas generators with FBCNN-A degradations and regression targets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from data_factory.degradations import (
    apply_fbcnn_double_jpeg,
    apply_subpixel_downsample,
    synthesize_matte_alpha_halo,
)
from data_factory.font_contours import render_typography_micro_canvas
from data_factory.svg_corpus import render_svg_supersampled

PROFILE_CLASS_NAMES = ("FlatVector", "TypographyMicro", "GradientArtwork", "PhotoVector")


def _make_flat_vector(rng: np.random.Generator, svg_paths: list[Path], size: int) -> np.ndarray:
    if svg_paths and rng.random() < 0.45:
        sp = svg_paths[int(rng.integers(0, len(svg_paths)))]
        img, has_grad = render_svg_supersampled(sp, size=size, ss=4)
        if not has_grad:
            return img
    bg = rng.uniform(0.05, 0.98, size=(1, 1, 3)).astype(np.float32)
    img = np.broadcast_to(bg, (size, size, 3)).copy()
    n_shapes = int(rng.integers(1, 5))
    for _ in range(n_shapes):
        col = tuple(float(c) for c in rng.uniform(0.05, 0.95, size=3))
        if rng.random() < 0.5:
            x0, y0 = int(rng.integers(4, size // 2)), int(rng.integers(4, size // 2))
            x1, y1 = int(rng.integers(size // 2 + 2, size - 2)), int(rng.integers(size // 2 + 2, size - 2))
            cv2.rectangle(img, (x0, y0), (x1, y1), col, thickness=-1)
        else:
            cx, cy = int(rng.integers(size // 4, 3 * size // 4)), int(rng.integers(size // 4, 3 * size // 4))
            rad = int(rng.integers(max(4, size // 8), max(6, size // 3)))
            cv2.circle(img, (cx, cy), rad, col, thickness=-1)
    if rng.random() < 0.25:
        alpha = np.where(np.linalg.norm(img - bg, axis=-1) > 0.05, 1.0, 0.0).astype(np.float32)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)
        mode = "white" if rng.random() < 0.5 else "dark"
        return synthesize_matte_alpha_halo(img, alpha, matte_mode=mode)
    return img


def _make_typography_micro(rng: np.random.Generator, font_paths: list[Path], size: int) -> np.ndarray:
    if font_paths and rng.random() < 0.65:
        return render_typography_micro_canvas(font_paths, rng, size=size)
    bg = float(rng.uniform(0.82, 0.98))
    fg = float(rng.uniform(0.02, 0.20))
    img = np.full((size, size, 3), bg, dtype=np.float32)
    step = int(rng.integers(6, 12))
    if rng.random() < 0.5:
        for y in range(6, size - 6, step):
            img[y : y + 1, 6 : size - 6] = fg
    else:
        for y in range(6, size - 8, 12):
            for x in range(6, size - 8, 10):
                img[y : y + 6, x : x + 2] = fg
                img[y : y + 1, x : x + 5] = fg
    return img


def _make_gradient_artwork(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(max(size - 1, 1))
    c0 = rng.uniform(0.0, 0.4, size=3).astype(np.float32)
    c1 = rng.uniform(0.6, 1.0, size=3).astype(np.float32)
    mode = float(rng.random())
    if mode < 0.4:
        t = (0.6 * xx + 0.4 * yy)[..., None]
        img = c0 * (1.0 - t) + c1 * t
    elif mode < 0.75:
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = np.cos(ang) * (xx - 0.5) + np.sin(ang) * (yy - 0.5) + 0.5
        t = np.clip(proj, 0.0, 1.0)[..., None]
        img = c0 * (1.0 - t) + c1 * t
    else:
        r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 1.414
        t = np.clip(r, 0.0, 1.0)[..., None]
        img = c0 * (1.0 - t) + c1 * t
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _make_photo_vector(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(max(size - 1, 1))
    base = np.stack(
        [
            0.35 + 0.4 * xx + 0.1 * np.sin(8.0 * yy),
            0.25 + 0.4 * yy + 0.1 * np.cos(7.0 * xx),
            0.40 + 0.2 * np.sin(5.0 * (xx + yy)),
        ],
        axis=-1,
    )
    low_freq = cv2.resize(
        rng.normal(0.0, 0.18, size=(max(4, size // 8), max(4, size // 8), 3)).astype(np.float32),
        (size, size),
        interpolation=cv2.INTER_CUBIC,
    )
    hi_freq = rng.uniform(-0.12, 0.12, size=(size, size, 3)).astype(np.float32)
    return np.clip(base + low_freq + hi_freq, 0.0, 1.0).astype(np.float32)


def generate_profile_sample(
    cls_idx: int,
    rng: np.random.Generator,
    font_paths: list[Path],
    svg_paths: list[Path],
) -> tuple[np.ndarray, float, float]:
    """Generate (image[H,W,3|4], q_dom, adaptive_mvc_lambda) for a Profile class."""
    size = int(rng.choice([48, 64, 96]))
    if cls_idx == 0:
        img = _make_flat_vector(rng, svg_paths, size)
        base_lambda = 0.15
    elif cls_idx == 1:
        img = _make_typography_micro(rng, font_paths, size)
        base_lambda = 0.12
    elif cls_idx == 2:
        img = _make_gradient_artwork(rng, size)
        base_lambda = 0.35
    else:
        img = _make_photo_vector(rng, size)
        base_lambda = 0.65

    if rng.random() < 0.20 and img.shape[2] == 3 and size >= 64:
        img = apply_subpixel_downsample(
            img,
            factor=0.75,
            phase_x=float(rng.uniform(0.0, 0.5)),
            phase_y=float(rng.uniform(0.0, 0.5)),
            kernel="linear_light" if rng.random() < 0.5 else "lanczos",
        )

    q_dom = 1.0
    if img.shape[2] == 3 and rng.random() < 0.45:
        img, q_dom = apply_fbcnn_double_jpeg(img, rng, qf_range=(20, 95))

    mvc_lambda = float(np.clip(base_lambda + 0.40 * (1.0 - q_dom), 0.05, 1.25))
    return img, q_dom, mvc_lambda
