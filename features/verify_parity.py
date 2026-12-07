"""Parity verifier comparing Python features against `kurva-eval dump-features` JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image

from export.kmlp_exporter import compute_feature_schema_hash
from features.corner_features import CORNER_FEATURE_NAMES, extract_corner_features_36
from features.corner_oklab import rgb_to_oklab_planes
from features.profile_features import PROFILE_FEATURE_NAMES, extract_profile_features_64

EXPECTED_CORNER_HASH = 0xFBCAAD2C747720E3
EXPECTED_PROFILE_HASH = 0x47191A7F8523AA7A


def _build_synthetic_rgba(width: int = 64, height: int = 64) -> np.ndarray:
    """Build a deterministic RGBA uint8 test image exercising all 64 profile features."""
    rng = np.random.default_rng(42)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., :3] = 240
    rgba[..., 3] = 255

    # Smooth horizontal gradient band in top-left quadrant.
    for x in range(32):
        rgba[4:20, x, 0] = int(30 + x * 6)
        rgba[4:20, x, 1] = int(200 - x * 4)
        rgba[4:20, x, 2] = 120

    # Sharp step block and 1px/2px thin strokes.
    rgba[24:44, 6:26, :3] = (20, 45, 160)
    rgba[28, 30:58, :3] = (15, 15, 15)
    rgba[32:34, 30:58, :3] = (210, 35, 35)

    # Small foreground component (4x4) and semi-transparent fringe.
    rgba[48:52, 10:14, :3] = (10, 10, 10)
    rgba[48:56, 40:56, 3] = rng.integers(32, 240, size=(8, 16), dtype=np.uint8)
    rgba[56:60, 48:56, 3] = 0
    return rgba


def _compare_vectors(label: str, actual: np.ndarray, expected: np.ndarray, tol: float) -> float:
    diffs = np.abs(actual - expected)
    max_diff = float(np.max(diffs))
    if max_diff >= tol:
        bad = [
            f"idx={i} actual={actual[i]:.7f} expected={expected[i]:.7f} diff={diffs[i]:.2e}"
            for i in range(len(actual))
            if diffs[i] >= tol
        ]
        raise AssertionError(f"{label} parity failed (max_diff={max_diff:.2e}): " + "; ".join(bad[:8]))
    return max_diff


def verify_schema_hashes() -> None:
    """Verify FNV-1a 64-bit schema hashes match Rust constants."""
    c_hash = compute_feature_schema_hash(CORNER_FEATURE_NAMES)
    p_hash = compute_feature_schema_hash(PROFILE_FEATURE_NAMES)
    if c_hash != EXPECTED_CORNER_HASH:
        raise AssertionError(f"Corner schema hash mismatch: 0x{c_hash:016x} != 0x{EXPECTED_CORNER_HASH:016x}")
    if p_hash != EXPECTED_PROFILE_HASH:
        raise AssertionError(f"Profile schema hash mismatch: 0x{p_hash:016x} != 0x{EXPECTED_PROFILE_HASH:016x}")


def verify_parity_payload(payload: dict[str, Any], tol: float = 1e-5) -> dict[str, float]:
    """Verify max absolute difference < tol for Corner (36) and Profile (64) records."""
    verify_schema_hashes()
    max_corner_diff = 0.0
    max_profile_diff = 0.0

    for item in payload.get("corner", []):
        expected = np.asarray(item["features"], dtype=np.float32)
        if expected.shape != (36,):
            raise ValueError(f"Expected 36 corner features, got {expected.shape}")
        if "points" in item:
            actual = extract_corner_features_36(
                points=np.asarray(item["points"], dtype=np.float64),
                vertex_idx=int(item["vertex_idx"]),
                closed=bool(item.get("closed", True)),
                local_image_stats=item.get("local_image_stats"),
            )
            max_corner_diff = max(max_corner_diff, _compare_vectors("Corner", actual, expected, tol))

    for item in payload.get("profile", []):
        expected = np.asarray(item["features"], dtype=np.float32)
        if expected.shape != (64,):
            raise ValueError(f"Expected 64 profile features, got {expected.shape}")
        if "image" in item:
            actual = extract_profile_features_64(np.asarray(item["image"], dtype=np.float32))
            max_profile_diff = max(max_profile_diff, _compare_vectors("Profile", actual, expected, tol))

    return {
        "max_corner_diff": max_corner_diff,
        "max_profile_diff": max_profile_diff,
        "corner_count": float(len(CORNER_FEATURE_NAMES)),
        "profile_count": float(len(PROFILE_FEATURE_NAMES)),
    }


def verify_against_kurva_repo(kurva_repo: Path, tol: float = 1e-5) -> dict[str, float]:
    """Invoke `kurva-eval dump-features` in `kurva_repo` and verify schema + numerical parity."""
    verify_schema_hashes()
    rgba = _build_synthetic_rgba(64, 64)
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = Path(tmpdir) / "parity_probe.png"
        json_path = Path(tmpdir) / "parity_dump.json"
        Image.fromarray(rgba, mode="RGBA").save(img_path)
        proc = subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "-p",
                "kurva-eval",
                "--",
                "dump-features",
                "--input",
                str(img_path),
                "--output",
                str(json_path),
            ],
            cwd=str(kurva_repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"kurva-eval dump-features failed: {proc.stderr.strip()}")
        dump = json.loads(json_path.read_text(encoding="utf-8"))

    if dump["corner_schema_hash"] != f"0x{EXPECTED_CORNER_HASH:016x}":
        raise AssertionError(f"Rust corner hash mismatch: {dump['corner_schema_hash']}")
    if dump["profile_schema_hash"] != f"0x{EXPECTED_PROFILE_HASH:016x}":
        raise AssertionError(f"Rust profile hash mismatch: {dump['profile_schema_hash']}")
    if dump["corner_feature_names"] != list(CORNER_FEATURE_NAMES):
        raise AssertionError("Corner feature names differ from Rust")
    if dump["profile_feature_names"] != list(PROFILE_FEATURE_NAMES):
        raise AssertionError("Profile feature names differ from Rust")

    expected_prof = np.asarray(dump["profile_64"], dtype=np.float32)
    actual_prof = extract_profile_features_64(rgba)
    max_profile_diff = _compare_vectors("Profile64", actual_prof, expected_prof, tol)

    # Exercise corner_36 with Oklab cues on synthetic contour over the same RGBA buffer.
    oklab_planes = rgb_to_oklab_planes(rgba[..., :3])
    pts = np.array([[float(i * 4 + 8), 24.0 if i < 5 else 24.0 + (i - 4) * 4.0] for i in range(9)])
    c36 = extract_corner_features_36(pts, 4, closed=False, oklab_planes=oklab_planes)
    if c36.shape != (36,) or not np.all(np.isfinite(c36)):
        raise AssertionError("Corner36 produced invalid or non-finite values")

    return {
        "max_profile_diff": max_profile_diff,
        "rust_corner_windows": float(len(dump.get("corner_36", []))),
        "corner_count": float(len(CORNER_FEATURE_NAMES)),
        "profile_count": float(len(PROFILE_FEATURE_NAMES)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Rust/Python feature parity.")
    parser.add_argument("--input", type=Path, default=None, help="Path to dump-features JSON.")
    parser.add_argument("--kurva-repo", type=Path, default=None, help="Path to kurva Rust repo.")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max allowed abs diff.")
    args = parser.parse_args()
    if args.kurva_repo is not None:
        report = verify_against_kurva_repo(args.kurva_repo, tol=args.tol)
    elif args.input is not None:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        report = verify_parity_payload(payload, tol=args.tol)
    else:
        raise SystemExit("Provide either --kurva-repo or --input")
    print(f"Parity verified: {report}")


if __name__ == "__main__":
    main()
