"""Pure-Python SVG parser & 4x supersampled rasterizer (zero native Cairo/librsvg deps)."""

from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw

from data_factory.synthetic_contours import ContourSample

_PATH_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?)")


def _parse_color(val: str | None) -> tuple[int, int, int] | None:
    if not val or val in ("none", "transparent"):
        return None
    s = val.strip().lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            return tuple(int(c * 2, 16) for c in h)  # type: ignore[return-value]
        if len(h) >= 6:
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if s == "black":
        return (0, 0, 0)
    if s == "white":
        return (255, 255, 255)
    return (80, 120, 180)


def _eval_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 8) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    u = 1.0 - t
    return (u**3) * p0 + (3 * u * u * t) * p1 + (3 * u * t * t) * p2 + (t**3) * p3


def _eval_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n: int = 6) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    u = 1.0 - t
    return (u * u) * p0 + (2 * u * t) * p1 + (t * t) * p2


def parse_svg_path_d(d: str) -> list[tuple[np.ndarray, list[str], bool]]:
    """Parse an SVG path `d` attribute into [(pts[M,2], seg_types, closed), ...]."""
    tokens = [m.group(0) for m in _PATH_CMD_RE.finditer(d)]
    subpaths: list[tuple[np.ndarray, list[str], bool]] = []
    pts: list[np.ndarray] = []
    types: list[str] = []
    cur = np.zeros(2, dtype=np.float64)
    start = np.zeros(2, dtype=np.float64)
    last_c2 = cur.copy()
    last_q1 = cur.copy()
    i, cmd = 0, ""

    def _num() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def _flush(closed: bool) -> None:
        if len(pts) >= 4:
            subpaths.append((np.vstack(pts), list(types), closed))
        pts.clear()
        types.clear()

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                _flush(True)
                cur = start.copy()
                continue
        rel = cmd.islower()
        op = cmd.upper()
        if op == "M":
            _flush(False)
            x, y = _num(), _num()
            cur = cur + np.array([x, y]) if rel else np.array([x, y])
            start = cur.copy()
            pts.append(cur[None, :])
            types.append("L")
            cmd = "l" if rel else "L"
        elif op == "L":
            x, y = _num(), _num()
            nxt = cur + np.array([x, y]) if rel else np.array([x, y])
            ts = np.linspace(0.0, 1.0, 5, endpoint=False)[1:, None]
            seg = cur[None, :] * (1.0 - ts) + nxt[None, :] * ts
            if len(seg):
                pts.append(seg)
                types.extend(["L"] * len(seg))
            pts.append(nxt[None, :])
            types.append("L")
            cur = nxt
        elif op in ("H", "V"):
            val = _num()
            nxt = cur.copy()
            nxt[0 if op == "H" else 1] = (cur[0 if op == "H" else 1] + val) if rel else val
            ts = np.linspace(0.0, 1.0, 4, endpoint=False)[1:, None]
            seg = cur[None, :] * (1.0 - ts) + nxt[None, :] * ts
            if len(seg):
                pts.append(seg)
                types.extend(["L"] * len(seg))
            pts.append(nxt[None, :])
            types.append("L")
            cur = nxt
        elif op == "C":
            c1 = np.array([_num(), _num()]) + (cur if rel else 0.0)
            c2 = np.array([_num(), _num()]) + (cur if rel else 0.0)
            end = np.array([_num(), _num()]) + (cur if rel else 0.0)
            seg = _eval_cubic(cur, c1, c2, end)
            pts.append(seg)
            types.extend(["C"] * len(seg))
            last_c2, cur = c2, end
        elif op == "S":
            c1 = 2 * cur - last_c2
            c2 = np.array([_num(), _num()]) + (cur if rel else 0.0)
            end = np.array([_num(), _num()]) + (cur if rel else 0.0)
            seg = _eval_cubic(cur, c1, c2, end)
            pts.append(seg)
            types.extend(["C"] * len(seg))
            last_c2, cur = c2, end
        elif op == "Q":
            q1 = np.array([_num(), _num()]) + (cur if rel else 0.0)
            end = np.array([_num(), _num()]) + (cur if rel else 0.0)
            seg = _eval_quad(cur, q1, end)
            pts.append(seg)
            types.extend(["C"] * len(seg))
            last_q1, cur = q1, end
        elif op == "T":
            q1 = 2 * cur - last_q1
            end = np.array([_num(), _num()]) + (cur if rel else 0.0)
            seg = _eval_quad(cur, q1, end)
            pts.append(seg)
            types.extend(["C"] * len(seg))
            last_q1, cur = q1, end
        elif op == "A":
            for _ in range(5):
                _ = _num()
            end = np.array([_num(), _num()]) + (cur if rel else 0.0)
            seg = _eval_quad(cur, 0.5 * (cur + end), end)
            pts.append(seg)
            types.extend(["C"] * len(seg))
            cur = end
        else:
            i += 1
    _flush(False)
    return subpaths


def extract_svg_corner_samples(svg_path: Path, rng: np.random.Generator, max_samples: int = 16) -> list[ContourSample]:
    """Extract labeled Corner samples from an SVG file's analytical path primitives."""
    samples: list[ContourSample] = []
    try:
        root = ET.fromstring(svg_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return samples

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag != "path" or "d" not in elem.attrib:
            continue
        try:
            subpaths = parse_svg_path_d(elem.attrib["d"])
        except Exception:
            continue
        for pts, types, closed in subpaths:
            n = len(pts)
            if n < 12:
                continue
            scale = float(rng.uniform(0.8, 3.0))
            pts_s = pts * scale + rng.normal(0.0, 0.12, size=pts.shape)
            for idx in rng.choice(n, size=min(6, n), replace=False):
                i = int(idx)
                p_prev, p_curr, p_next = pts_s[(i - 2) % n], pts_s[i], pts_s[(i + 2) % n]
                v1, v2 = p_curr - p_prev, p_next - p_curr
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 < 1e-5 or n2 < 1e-5:
                    continue
                turn = float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))
                pt, ct = types[(i - 1) % n], types[i]
                if pt == "L" and ct == "L" and turn > 0.25:
                    lbl = 1
                elif pt != ct and turn > 0.20:
                    lbl = 2
                else:
                    va = p_curr - pts_s[(i - 3) % n]
                    vb = pts_s[(i - 1) % n] - p_curr
                    vc = pts_s[(i + 1) % n] - p_curr
                    vd = pts_s[(i + 3) % n] - p_curr
                    c1 = float(va[0] * vb[1] - va[1] * vb[0])
                    c2 = float(vc[0] * vd[1] - vc[1] * vd[0])
                    lbl = 3 if (c1 * c2 < -1e-2 and turn > 0.05) else 0
                samples.append(ContourSample(points=pts_s, vertex_idx=i, label=lbl, closed=closed))
                if len(samples) >= max_samples:
                    return samples
    return samples


def render_svg_supersampled(svg_path: Path, size: int = 64, ss: int = 4) -> tuple[np.ndarray, bool]:
    """Rasterize an SVG at 4x supersampling and return (rgb_f32[H,W,3], has_gradient)."""
    hi = size * ss
    img = Image.new("RGB", (hi, hi), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    has_grad = False
    try:
        root = ET.fromstring(svg_path.read_text(encoding="utf-8", errors="ignore"))
        vb = root.attrib.get("viewBox", "0 0 24 24").replace(",", " ").split()
        vb_x, vb_y = float(vb[0]), float(vb[1])
        vb_w, vb_h = max(float(vb[2]), 1.0), max(float(vb[3]), 1.0)
        sx, sy = hi / vb_w, hi / vb_h
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag in ("linearGradient", "radialGradient"):
                has_grad = True
            fill = _parse_color(elem.attrib.get("fill", "#202020"))
            stroke = _parse_color(elem.attrib.get("stroke"))
            if tag == "path" and "d" in elem.attrib:
                for pts, _, closed in parse_svg_path_d(elem.attrib["d"]):
                    poly = [((p[0] - vb_x) * sx, (p[1] - vb_y) * sy) for p in pts]
                    if len(poly) >= 3 and fill and closed:
                        draw.polygon(poly, fill=fill)
                    if len(poly) >= 2 and stroke:
                        draw.line(poly, fill=stroke, width=max(1, ss))
            elif tag == "circle":
                cx = (float(elem.attrib.get("cx", 0)) - vb_x) * sx
                cy = (float(elem.attrib.get("cy", 0)) - vb_y) * sy
                r = float(elem.attrib.get("r", 1)) * min(sx, sy)
                if fill:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
            elif tag == "rect":
                rx = (float(elem.attrib.get("x", 0)) - vb_x) * sx
                ry = (float(elem.attrib.get("y", 0)) - vb_y) * sy
                rw = float(elem.attrib.get("width", 0)) * sx
                rh = float(elem.attrib.get("height", 0)) * sy
                if fill and rw > 0 and rh > 0:
                    draw.rectangle([rx, ry, rx + rw, ry + rh], fill=fill)
    except Exception:
        pass
    down = cv2.resize(np.asarray(img, dtype=np.uint8), (size, size), interpolation=cv2.INTER_AREA)
    return down.astype(np.float32) / 255.0, has_grad
