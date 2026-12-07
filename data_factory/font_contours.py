"""Real glyph analytical contour and rasterized polyline extractor using fontTools & freetype-py."""

from __future__ import annotations

from pathlib import Path

import cv2
import freetype
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont
import numpy as np

from data_factory.synthetic_contours import ContourSample

_GLYPHS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789&@#$%?!")


def _eval_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, ts: np.ndarray) -> np.ndarray:
    u = (1.0 - ts)[:, None]
    t = ts[:, None]
    return (u * u) * p0 + (2.0 * u * t) * p1 + (t * t) * p2


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, ts: np.ndarray) -> np.ndarray:
    u = (1.0 - ts)[:, None]
    t = ts[:, None]
    return (u**3) * p0 + (3 * u * u * t) * p1 + (3 * u * t * t) * p2 + (t**3) * p3


def _unpack_qcurve_segments(p0: tuple[float, float], pts: tuple[tuple[float, float], ...]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if len(pts) == 1:
        return []
    segs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cur = np.array(p0, dtype=np.float64)
    for i in range(len(pts) - 1):
        ctrl = np.array(pts[i], dtype=np.float64)
        if i == len(pts) - 2:
            end = np.array(pts[-1], dtype=np.float64)
        else:
            nxt = np.array(pts[i + 1], dtype=np.float64)
            end = 0.5 * (ctrl + nxt)
        segs.append((cur, ctrl, end))
        cur = end
    return segs


def _extract_analytical_glyph(font_path: Path, char: str, target_px: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (points[M, 2], vertex_labels[M]) for closed contours of a glyph."""
    with TTFont(font_path, lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
        gname = cmap.get(ord(char))
        if not gname:
            return []
        upem = float(tt["head"].unitsPerEm or 1000)
        scale = target_px / upem
        gset = tt.getGlyphSet()
        pen = RecordingPen()
        gset[gname].draw(pen)

    contours: list[tuple[np.ndarray, np.ndarray]] = []
    pts_list: list[np.ndarray] = []
    seg_types: list[str] = []  # 'L' or 'C' per point
    cur = np.zeros(2, dtype=np.float64)
    start = np.zeros(2, dtype=np.float64)

    def _flush() -> None:
        if len(pts_list) < 12:
            return
        pts = np.vstack(pts_list) * scale
        n = len(pts)
        labels = np.zeros(n, dtype=np.int64)
        for i in range(n):
            prev_t = seg_types[(i - 1) % n]
            curr_t = seg_types[i]
            p_prev = pts[(i - 2) % n]
            p_curr = pts[i]
            p_next = pts[(i + 2) % n]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            turn = 0.0
            if n1 > 1e-5 and n2 > 1e-5:
                cos_t = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
                turn = float(np.arccos(cos_t))
            if prev_t == "L" and curr_t == "L" and turn > 0.22:
                labels[i] = 1  # LineLine
            elif prev_t != curr_t and turn > 0.18:
                labels[i] = 2  # CurveLine
            else:
                p_m3 = pts[(i - 3) % n]
                p_p3 = pts[(i + 3) % n]
                v_a = p_curr - p_m3
                v_b = pts[(i - 1) % n] - p_curr
                v_c = pts[(i + 1) % n] - p_curr
                v_d = p_p3 - p_curr
                c1 = float(v_a[0] * v_b[1] - v_a[1] * v_b[0])
                c2 = float(v_c[0] * v_d[1] - v_c[1] * v_d[0])
                if c1 * c2 < -1e-2 and turn > 0.05:
                    labels[i] = 3  # InflectionAnchor
                else:
                    labels[i] = 0  # SingleCurve
        contours.append((pts, labels))

    for op, args in pen.value:
        if op == "moveTo":
            _flush()
            pts_list.clear()
            seg_types.clear()
            cur = np.array(args[0], dtype=np.float64)
            start = cur.copy()
        elif op == "lineTo":
            nxt = np.array(args[0], dtype=np.float64)
            ts = np.linspace(0.0, 1.0, 5, endpoint=False)
            seg = cur[None, :] * (1.0 - ts[:, None]) + nxt[None, :] * ts[:, None]
            pts_list.append(seg)
            seg_types.extend(["L"] * len(seg))
            cur = nxt
        elif op == "qCurveTo":
            for p0, p1, p2 in _unpack_qcurve_segments((cur[0], cur[1]), args):
                seg = _eval_quad(p0, p1, p2, np.linspace(0.0, 1.0, 6, endpoint=False))
                pts_list.append(seg)
                seg_types.extend(["C"] * len(seg))
                cur = p2
        elif op == "curveTo":
            p1, p2, p3 = [np.array(a, dtype=np.float64) for a in args[:3]]
            seg = _eval_cubic(cur, p1, p2, p3, np.linspace(0.0, 1.0, 8, endpoint=False))
            pts_list.append(seg)
            seg_types.extend(["C"] * len(seg))
            cur = p3
        elif op in ("closePath", "endPath"):
            if np.linalg.norm(cur - start) > 1e-3:
                ts = np.linspace(0.0, 1.0, 4, endpoint=False)
                seg = cur[None, :] * (1.0 - ts[:, None]) + start[None, :] * ts[:, None]
                pts_list.append(seg)
                seg_types.extend(["L"] * len(seg))
            _flush()
            pts_list.clear()
            seg_types.clear()
    _flush()
    return contours


def extract_font_corner_samples(
    font_path: Path,
    rng: np.random.Generator,
    max_samples: int = 32,
) -> list[ContourSample]:
    """Extract labeled Corner samples from real font glyphs (analytical + rasterized)."""
    samples: list[ContourSample] = []
    chars = rng.choice(_GLYPHS, size=min(10, len(_GLYPHS)), replace=False)
    for ch in chars:
        px_size = float(rng.uniform(14.0, 96.0))
        try:
            contours = _extract_analytical_glyph(font_path, str(ch), px_size)
        except Exception:
            continue
        for pts, labels in contours:
            if len(pts) < 12:
                continue
            for cls in (1, 2, 3, 0):
                idxs = np.where(labels == cls)[0]
                if len(idxs) == 0:
                    continue
                pick = int(rng.choice(idxs))
                noise = rng.normal(0.0, float(rng.uniform(0.05, 0.25)), size=pts.shape)
                samples.append(ContourSample(points=pts + noise, vertex_idx=pick, label=cls, closed=True))
                if len(samples) >= max_samples:
                    return samples
    return samples


def render_typography_micro_canvas(
    font_paths: list[Path],
    rng: np.random.Generator,
    size: int = 64,
) -> np.ndarray:
    """Render a real multi-glyph micro-typography canvas using freetype-py."""
    bg = float(rng.uniform(0.82, 0.99)) if rng.random() < 0.7 else float(rng.uniform(0.02, 0.18))
    fg = float(rng.uniform(0.02, 0.22)) if bg > 0.5 else float(rng.uniform(0.78, 0.99))
    canvas = np.full((size, size, 3), bg, dtype=np.float32)
    if not font_paths:
        return canvas

    fpath = font_paths[int(rng.integers(0, len(font_paths)))]
    px = int(rng.integers(7, 22))
    try:
        face = freetype.Face(str(fpath))
        face.set_pixel_sizes(0, px)
        y_cursor = px + 2
        while y_cursor < size - 2:
            x_cursor = int(rng.integers(2, 8))
            for _ in range(8):
                ch = _GLYPHS[int(rng.integers(0, len(_GLYPHS)))]
                face.load_char(ch, freetype.FT_LOAD_RENDER)
                bm = face.glyph.bitmap
                if bm.width > 0 and bm.rows > 0:
                    arr = np.array(bm.buffer, dtype=np.float32).reshape(bm.rows, bm.width) / 255.0
                    y0 = max(0, y_cursor - face.glyph.bitmap_top)
                    x0 = max(0, x_cursor + face.glyph.bitmap_left)
                    y1 = min(size, y0 + bm.rows)
                    x1 = min(size, x0 + bm.width)
                    if y1 > y0 and x1 > x0:
                        a = arr[: y1 - y0, : x1 - x0, None]
                        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - a) + fg * a
                x_cursor += max(4, (face.glyph.advance.x >> 6) + 1)
                if x_cursor >= size - 4:
                    break
            y_cursor += max(px + 2, int(px * 1.25))
    except Exception:
        pass
    return np.clip(canvas, 0.0, 1.0)
