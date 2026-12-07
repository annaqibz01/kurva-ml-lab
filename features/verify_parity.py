"""Parity verifier comparing Python features against `kurva-eval dump-features` JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from features.corner_features import CORNER_FEATURE_NAMES, extract_corner_features_36
from features.profile_features import PROFILE_FEATURE_NAMES, extract_profile_features_64


def verify_parity_payload(payload: dict[str, Any], tol: float = 1e-5) -> dict[str, float]:
    """Verify max absolute difference < tol for Corner (36) and Profile (64) records."""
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
            diff = float(np.max(np.abs(actual - expected)))
            max_corner_diff = max(max_corner_diff, diff)

    for item in payload.get("profile", []):
        expected = np.asarray(item["features"], dtype=np.float32)
        if expected.shape != (64,):
            raise ValueError(f"Expected 64 profile features, got {expected.shape}")
        if "image" in item:
            actual = extract_profile_features_64(np.asarray(item["image"], dtype=np.float32))
            diff = float(np.max(np.abs(actual - expected)))
            max_profile_diff = max(max_profile_diff, diff)

    if max_corner_diff >= tol:
        raise AssertionError(f"Corner parity failed: max_abs_diff={max_corner_diff} >= {tol}")
    if max_profile_diff >= tol:
        raise AssertionError(f"Profile parity failed: max_abs_diff={max_profile_diff} >= {tol}")

    return {
        "max_corner_diff": max_corner_diff,
        "max_profile_diff": max_profile_diff,
        "corner_count": float(len(CORNER_FEATURE_NAMES)),
        "profile_count": float(len(PROFILE_FEATURE_NAMES)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Rust/Python feature parity.")
    parser.add_argument("--input", type=Path, required=True, help="Path to dump-features JSON.")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max allowed abs diff.")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    report = verify_parity_payload(payload, tol=args.tol)
    print(f"Parity verified: {report}")


if __name__ == "__main__":
    main()
