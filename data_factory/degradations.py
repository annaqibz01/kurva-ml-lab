"""Real-world image degradation pipelines for Profile MLP training."""

from __future__ import annotations

import io
from typing import Literal

import cv2
import numpy as np
from PIL import Image


def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def _jpeg_roundtrip_420(rgb_u8: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    pil = Image.fromarray(rgb_u8, mode="RGB")
    pil.save(buf, format="JPEG", quality=int(quality), subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def apply_fbcnn_double_jpeg(
    image: np.ndarray,
    rng: np.random.Generator,
    qf_range: tuple[int, int] = (20, 95),
    scale_range: tuple[float, float] = (0.75, 1.0),
) -> tuple[np.ndarray, float]:
    """Apply FBCNN-A non-aligned double-JPEG degradation and return (srgb_f32, q_dom)."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    rgb_u8 = np.clip(np.round(arr[..., :3] * 255.0), 0, 255).astype(np.uint8)
    h, w = rgb_u8.shape[:2]

    qf1 = int(rng.integers(qf_range[0], qf_range[1] + 1))
    qf2 = int(rng.integers(qf_range[0], qf_range[1] + 1))
    j1 = _jpeg_roundtrip_420(rgb_u8, qf1)

    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    rh = max(8, int(round(h * scale)))
    rw = max(8, int(round(w * scale)))
    if (rh, rw) != (h, w):
        resized = cv2.resize(j1, (rw, rh), interpolation=cv2.INTER_AREA)
        j1 = cv2.resize(resized, (w, h), interpolation=cv2.INTER_CUBIC)

    sx = int(rng.integers(0, 8))
    sy = int(rng.integers(0, 8))
    shifted = np.roll(j1, shift=(sy, sx), axis=(0, 1))
    j2 = _jpeg_roundtrip_420(shifted, qf2)
    restored = np.roll(j2, shift=(-sy, -sx), axis=(0, 1))

    q_dom = float(min(qf1, qf2)) / 100.0
    return (restored.astype(np.float32) / 255.0), q_dom


def apply_subpixel_downsample(
    image: np.ndarray,
    factor: float = 0.5,
    phase_x: float = 0.25,
    phase_y: float = 0.25,
    kernel: Literal["lanczos", "mitchell", "linear_light"] = "lanczos",
) -> np.ndarray:
    """Downsample image with subpixel phase shift in sRGB or linear-light."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    h, w = arr.shape[:2]
    work = _srgb_to_linear(arr[..., :3]) if kernel == "linear_light" else arr[..., :3]

    mat = np.array([[1.0, 0.0, phase_x], [0.0, 1.0, phase_y]], dtype=np.float32)
    shifted = cv2.warpAffine(work, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    out_w = max(4, int(round(w * factor)))
    out_h = max(4, int(round(h * factor)))
    interp = cv2.INTER_LANCZOS4 if kernel == "lanczos" else cv2.INTER_CUBIC
    down = cv2.resize(shifted, (out_w, out_h), interpolation=interp)
    if kernel == "linear_light":
        down = _linear_to_srgb(down)
    return np.clip(down, 0.0, 1.0).astype(np.float32)


def synthesize_matte_alpha_halo(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    matte_mode: Literal["dark", "white"] = "white",
    halo_strength: float = 0.65,
) -> np.ndarray:
    """Synthesize dark/white-matte alpha edge halos returning HxWx4 float32 RGBA."""
    rgb = np.clip(np.asarray(fg_rgb, dtype=np.float32), 0.0, 1.0)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    matte_val = 0.0 if matte_mode == "dark" else 1.0
    semi = (a > 0.01) & (a < 0.99)
    blend = halo_strength * (1.0 - a)
    out_rgb = np.where(semi[..., None], rgb * (1.0 - blend[..., None]) + matte_val * blend[..., None], rgb)
    return np.concatenate([np.clip(out_rgb, 0.0, 1.0), a[..., None]], axis=-1).astype(np.float32)
