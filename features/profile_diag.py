"""Auxiliary diagnostic kernels for the 64-feature Profile extractor matching Rust."""

from __future__ import annotations

import math

import numpy as np


def clamp01(v: float) -> np.float32:
    """Clamp finite scalar to [0.0, 1.0] as float32."""
    if not math.isfinite(v):
        return np.float32(0.0)
    f = float(np.float32(v))
    if f < 0.0:
        return np.float32(0.0)
    if f > 1.0:
        return np.float32(1.0)
    return np.float32(f)


def hist_quantile(hist: np.ndarray, total: int, num: int, den: int) -> np.float32:
    """Compute exact 256-bin histogram quantile matching Rust hist_quantile."""
    if total == 0:
        return np.float32(0.0)
    target = max((total * num) // den, 1)
    acc = 0
    for i in range(256):
        acc += int(hist[i])
        if acc >= target:
            return np.float32((i + 0.5) / 256.0)
    return np.float32(1.0)


def compute_repeat_score(
    lab_l: np.ndarray, lab_a: np.ndarray, lab_b: np.ndarray, factor: int
) -> float:
    """Compute block-repeat score for integer upscaling detection."""
    h, w = lab_l.shape
    if factor < 2 or w < factor * 2 or h < factor * 2:
        return 0.0
    bh, bw = h // factor, w // factor
    h_use, w_use = bh * factor, bw * factor
    l_blk = lab_l[:h_use, :w_use].reshape(bh, factor, bw, factor)
    a_blk = lab_a[:h_use, :w_use].reshape(bh, factor, bw, factor)
    b_blk = lab_b[:h_use, :w_use].reshape(bh, factor, bw, factor)

    l0 = l_blk[:, 0:1, :, 0:1]
    a0 = a_blk[:, 0:1, :, 0:1]
    b0 = b_blk[:, 0:1, :, 0:1]
    same = (
        (np.abs(l_blk - l0) <= np.float32(0.004))
        & (np.abs(a_blk - a0) <= np.float32(0.004))
        & (np.abs(b_blk - b0) <= np.float32(0.004))
    )
    matched = int(np.sum(np.all(same, axis=(1, 3))))
    total = bh * bw
    return float(matched) / float(max(total, 1))


def small_component_stats(
    lab_l: np.ndarray,
) -> tuple[np.float32, np.float32, np.float32, np.float32]:
    """Compute small foreground connected-component statistics matching Rust."""
    h, w = lab_l.shape
    n = w * h
    if w < 4 or h < 4 or n == 0:
        return np.float32(0.0), np.float32(0.0), np.float32(0.0), np.float32(0.0)

    border_sum = float(np.sum(lab_l[0, :]) + np.sum(lab_l[h - 1, :]))
    border_cnt = 2 * w
    if h > 2:
        border_sum += float(np.sum(lab_l[1 : h - 1, 0]) + np.sum(lab_l[1 : h - 1, w - 1]))
        border_cnt += 2 * (h - 2)
    bg_l = np.float32(border_sum / float(max(border_cnt, 1)))
    fg = (np.abs(lab_l - bg_l) > np.float32(0.10)).ravel().tolist()

    visited = [False] * n
    cc_count = 0
    small_count = 0
    area_sum = 0.0
    aspect_sum = 0.0
    fill_sum = 0.0

    for start in range(n):
        if not fg[start] or visited[start]:
            continue
        visited[start] = True
        stack = [start]
        area = 0
        min_x, max_x, min_y, max_y = w, 0, h, 0
        while stack:
            idx = stack.pop()
            x, y = idx % w, idx // w
            area += 1
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            if x > 0 and fg[idx - 1] and not visited[idx - 1]:
                visited[idx - 1] = True
                stack.append(idx - 1)
            if x + 1 < w and fg[idx + 1] and not visited[idx + 1]:
                visited[idx + 1] = True
                stack.append(idx + 1)
            if y > 0 and fg[idx - w] and not visited[idx - w]:
                visited[idx - w] = True
                stack.append(idx - w)
            if y + 1 < h and fg[idx + w] and not visited[idx + w]:
                visited[idx + w] = True
                stack.append(idx + w)
        cc_count += 1
        if 4 <= area <= 256:
            small_count += 1
            bw = float(max_x - min_x + 1)
            bh = float(max_y - min_y + 1)
            area_sum += float(area) / 256.0
            aspect_sum += min(bw, bh) / max(max(bw, bh), 1.0)
            fill_sum += float(area) / max(bw * bh, 1.0)

    small_f = float(max(small_count, 1))
    norm_denom = max(float(n) / 256.0, 1.0)
    return (
        clamp01(float(small_count) / norm_denom),
        clamp01(area_sum / small_f) if small_count > 0 else np.float32(0.0),
        clamp01(aspect_sum / small_f) if (cc_count > 0 and small_count > 0) else np.float32(0.0),
        clamp01(fill_sum / small_f) if small_count > 0 else np.float32(0.0),
    )


def border_uniformity(lab_l: np.ndarray, lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    """Compute fraction of border pixels within 0.025 Oklab distance of top-left pixel."""
    h, w = lab_l.shape
    if w == 0 or h == 0:
        return 0.0
    l0, a0, b0 = lab_l[0, 0], lab_a[0, 0], lab_b[0, 0]

    def _count_line(ls: np.ndarray, as_: np.ndarray, bs: np.ndarray) -> tuple[int, int]:
        d = np.hypot(ls - l0, np.hypot(as_ - a0, bs - b0))
        return int(np.sum(d < np.float32(0.025))), int(ls.size)

    s1, t1 = _count_line(lab_l[0, :], lab_a[0, :], lab_b[0, :])
    s2, t2 = _count_line(lab_l[h - 1, :], lab_a[h - 1, :], lab_b[h - 1, :])
    same, total = s1 + s2, t1 + t2
    if h > 2:
        s3, t3 = _count_line(lab_l[1 : h - 1, 0], lab_a[1 : h - 1, 0], lab_b[1 : h - 1, 0])
        s4, t4 = _count_line(lab_l[1 : h - 1, w - 1], lab_a[1 : h - 1, w - 1], lab_b[1 : h - 1, w - 1])
        same += s3 + s4
        total += t3 + t4
    return float(same) / float(max(total, 1))
