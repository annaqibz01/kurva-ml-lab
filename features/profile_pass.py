"""Interior pass kernels for the 64-feature Profile extractor matching Rust."""

from __future__ import annotations

import math

import numpy as np

from features.profile_diag import clamp01, compute_repeat_score, hist_quantile


def _unique_bin_count(
    nl: np.ndarray, na: np.ndarray, nb: np.ndarray, bins: int
) -> int:
    b_f = np.float32(bins)
    ql = (nl * b_f).astype(np.int32)
    qa = (na * b_f).astype(np.int32)
    qb = (nb * b_f).astype(np.int32)
    packed = ql * (bins * bins) + qa * bins + qb
    return int(np.unique(packed).size)


def fill_quantiles_and_grid(
    lab_l: np.ndarray, lab_a: np.ndarray, lab_b: np.ndarray, feat: np.ndarray
) -> None:
    """Populate Oklab bin counts, quantiles, JPEG 8x8/4x4 grid ratios, and repeat scores."""
    h, w = lab_l.shape
    nl = np.clip(lab_l, np.float32(0.0), np.float32(0.9999))
    na = np.clip((lab_a + np.float32(0.4)) / np.float32(0.8), np.float32(0.0), np.float32(0.9999))
    nb = np.clip((lab_b + np.float32(0.4)) / np.float32(0.8), np.float32(0.0), np.float32(0.9999))

    hl = np.bincount((nl * np.float32(256.0)).astype(np.int32).ravel(), minlength=256)
    ha = np.bincount((na * np.float32(256.0)).astype(np.int32).ravel(), minlength=256)
    hb = np.bincount((nb * np.float32(256.0)).astype(np.int32).ravel(), minlength=256)

    feat[0] = clamp01(float(_unique_bin_count(nl, na, nb, 4)) / 64.0)
    feat[1] = clamp01(math.log(1.0 + _unique_bin_count(nl, na, nb, 8)) / math.log(513.0))
    feat[2] = clamp01(math.log(1.0 + _unique_bin_count(nl, na, nb, 16)) / math.log(4097.0))
    feat[3] = clamp01(math.log(1.0 + _unique_bin_count(nl, na, nb, 32)) / math.log(32769.0))

    tot = w * h
    for k, (num, den) in enumerate(((1, 10), (1, 4), (1, 2), (3, 4), (9, 10))):
        feat[4 + k] = hist_quantile(hl, tot, num, den)
        feat[9 + k] = hist_quantile(ha, tot, num, den)
        feat[14 + k] = hist_quantile(hb, tot, num, den)

    dl_x = np.abs(lab_l[:, 1:] - lab_l[:, :-1])
    dc_x = np.hypot(lab_a[:, 1:] - lab_a[:, :-1], lab_b[:, 1:] - lab_b[:, :-1])
    dl_y = np.abs(lab_l[1:, :] - lab_l[:-1, :])
    dc_y = np.hypot(lab_a[1:, :] - lab_a[:-1, :], lab_b[1:, :] - lab_b[:-1, :])

    xs = np.arange(1, w)
    ys = np.arange(1, h)
    px_l = [float(np.sum(dl_x[:, (xs & 7) == p], dtype=np.float64)) for p in range(8)]
    px_c = [float(np.sum(dc_x[:, (xs & 7) == p], dtype=np.float64)) for p in range(8)]
    px_n = [int(np.sum((xs & 7) == p)) * h for p in range(8)]

    py_l = [float(np.sum(dl_y[(ys & 7) == p, :], dtype=np.float64)) for p in range(8)]
    py_c = [float(np.sum(dc_y[(ys & 7) == p, :], dtype=np.float64)) for p in range(8)]
    py_n = [int(np.sum((ys & 7) == p)) * w for p in range(8)]

    sub4_b = float(np.sum(dl_x[:, (xs & 3) == 0], dtype=np.float64)) + float(
        np.sum(dl_y[(ys & 3) == 0, :], dtype=np.float64)
    )
    sub4_bn = int(np.sum((xs & 3) == 0)) * h + int(np.sum((ys & 3) == 0)) * w
    sub4_i = float(np.sum(dl_x[:, (xs & 3) != 0], dtype=np.float64)) + float(
        np.sum(dl_y[(ys & 3) != 0, :], dtype=np.float64)
    )
    sub4_in = int(np.sum((xs & 3) != 0)) * h + int(np.sum((ys & 3) != 0)) * w

    c420_xm = (xs & 1) == 1
    c420_xn = int(np.sum(c420_xm)) * h
    c420_x0 = int(np.sum(dc_x[:, c420_xm] < np.float32(0.005)))
    c420_ym = (ys & 1) == 1
    c420_yn = int(np.sum(c420_ym)) * w
    c420_y0 = int(np.sum(dc_y[c420_ym, :] < np.float32(0.005)))

    xr, yr, cr = [], [], []
    for p in range(8):
        ix_sum = sum(px_l[q] for q in range(8) if q != p)
        ix_cnt = sum(px_n[q] for q in range(8) if q != p)
        iy_sum = sum(py_l[q] for q in range(8) if q != p)
        iy_cnt = sum(py_n[q] for q in range(8) if q != p)
        ic_sum = sum(px_c[q] + py_c[q] for q in range(8) if q != p)
        ic_cnt = sum(px_n[q] + py_n[q] for q in range(8) if q != p)

        vx = (px_l[p] / float(max(px_n[p], 1))) / (ix_sum / float(max(ix_cnt, 1)) + 1.0e-4) - 1.0
        vy = (py_l[p] / float(max(py_n[p], 1))) / (iy_sum / float(max(iy_cnt, 1)) + 1.0e-4) - 1.0
        vc = ((px_c[p] + py_c[p]) / float(max(px_n[p] + py_n[p], 1))) / (
            ic_sum / float(max(ic_cnt, 1)) + 1.0e-4
        ) - 1.0
        xr.append(min(max(vx, 0.0), 2.0) * 0.5)
        yr.append(min(max(vy, 0.0), 2.0) * 0.5)
        cr.append(min(max(vc, 0.0), 2.0) * 0.5)

    max_xr, max_yr = max(xr), max(yr)
    all_r = sorted(xr + yr)
    feat[20] = clamp01(max_xr)
    feat[21] = clamp01(max_yr)
    feat[22] = clamp01(0.5 * (xr[0] + yr[0]))
    feat[23] = clamp01(max(xr[1:] + yr[1:]))
    feat[24] = clamp01(max(max(max_xr, max_yr) - all_r[8], 0.0))
    feat[25] = clamp01(float(c420_x0) / float(max(c420_xn, 1)))
    feat[26] = clamp01(float(c420_y0) / float(max(c420_yn, 1)))
    sub4_r = (sub4_b / float(max(sub4_bn, 1))) / (sub4_i / float(max(sub4_in, 1)) + 1.0e-4) - 1.0
    feat[29] = clamp01(min(max(sub4_r, 0.0), 2.0) * 0.5)
    feat[32] = clamp01(max(cr))
    feat[33] = clamp01(compute_repeat_score(lab_l, lab_a, lab_b, 2))
    feat[34] = clamp01(compute_repeat_score(lab_l, lab_a, lab_b, 3))
    feat[35] = clamp01(compute_repeat_score(lab_l, lab_a, lab_b, 4))
