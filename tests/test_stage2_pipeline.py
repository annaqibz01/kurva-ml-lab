"""Unit tests for Stage 2 corpus parsing, dataset builders, and two-stage QAT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data_factory.build_datasets import build_corner_dataset, build_profile_dataset
from data_factory.font_contours import extract_font_corner_samples, render_typography_micro_canvas
from data_factory.profile_canvases import generate_profile_sample
from data_factory.svg_corpus import extract_svg_corner_samples, parse_svg_path_d, render_svg_supersampled
from train.train_corner import train_corner
from train.train_profile import train_profile


def test_svg_parser_and_supersampled_render(tmp_path: Path) -> None:
    svg_file = tmp_path / "icon.svg"
    svg_file.write_text(
        '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M 2 2 L 20 2 C 22 10 22 14 20 22 L 2 22 Z" fill="#1e88e5"/>'
        "</svg>",
        encoding="utf-8",
    )
    subpaths = parse_svg_path_d("M 2 2 L 20 2 C 22 10 22 14 20 22 L 2 22 Z")
    assert len(subpaths) == 1 and subpaths[0][2] is True
    rng = np.random.default_rng(7)
    samples = extract_svg_corner_samples(svg_file, rng, max_samples=8)
    assert len(samples) >= 1
    img, has_grad = render_svg_supersampled(svg_file, size=32, ss=2)
    assert img.shape == (32, 32, 3) and not has_grad
    assert 0.0 <= float(img.min()) <= float(img.max()) <= 1.0


def test_font_contour_and_profile_canvas() -> None:
    win_fonts = sorted(Path("C:/Windows/Fonts").glob("*.ttf"))
    rng = np.random.default_rng(13)
    if win_fonts:
        samples = extract_font_corner_samples(win_fonts[0], rng, max_samples=8)
        assert len(samples) >= 1
        canvas = render_typography_micro_canvas([win_fonts[0]], rng, size=48)
        assert canvas.shape == (48, 48, 3)

    for cls in range(4):
        img, q_dom, lam = generate_profile_sample(cls, rng, win_fonts[:1], [])
        assert img.ndim == 3 and img.shape[2] in (3, 4)
        assert 0.2 <= q_dom <= 1.0
        assert 0.05 <= lam <= 1.25


def test_small_dataset_build_and_two_stage_qat(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "fonts").mkdir(parents=True)
    (raw_dir / "svgs").mkdir(parents=True)
    c_npz = build_corner_dataset(tmp_path / "corner.npz", num_samples=160, raw_dir=raw_dir, workers=1, seed=11)
    p_npz = build_profile_dataset(tmp_path / "profile.npz", num_samples=64, raw_dir=raw_dir, workers=1, seed=11)

    c_data = np.load(c_npz)
    assert c_data["features"].shape == (160, 48)
    p_data = np.load(p_npz)
    assert p_data["features"].shape == (64, 64)
    assert p_data["q_dom"].shape == (64,)

    torch.set_num_threads(2)
    c_bin = train_corner(
        epochs=4,
        batch_size=32,
        output_path=tmp_path / "c.bin",
        checkpoint_path=tmp_path / "c.pt",
        data_path=c_npz,
    )
    p_bin = train_profile(
        epochs=4,
        batch_size=16,
        output_path=tmp_path / "p.bin",
        checkpoint_path=tmp_path / "p.pt",
        data_path=p_npz,
    )
    assert c_bin.stat().st_size == 259_968
    assert p_bin.stat().st_size == 1_762_560
