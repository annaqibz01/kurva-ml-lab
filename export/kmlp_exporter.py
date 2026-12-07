"""KMLP v1 little-endian 64-byte aligned binary exporter, reader, and smoke-test CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

MAGIC = b"KMLP"
VERSION = 1
MODEL_KIND_CORNER = 1
MODEL_KIND_PROFILE = 2
ACT_IDENTITY = 0
ACT_LEAKY_RELU_0_1 = 1

_HEADER_STRUCT = struct.Struct("<4sIIQIfI")
_LAYER_DESC_STRUCT = struct.Struct("<IIII")
_FNV1A_OFFSET_BASIS = 0xCBF29CE484222325
_FNV1A_PRIME = 0x100000001B3
_U64_MASK = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class KmlpLayer:
    """Decoded KMLP v1 layer descriptor and quantized tensors."""

    in_dim: int
    out_dim: int
    activation: int
    has_residual: int
    weight_scales: np.ndarray
    biases: np.ndarray
    weights_i8: np.ndarray


@dataclass(frozen=True)
class KmlpArtifact:
    """Decoded KMLP v1 binary artifact."""

    version: int
    model_kind: int
    feature_schema_hash: int
    temperature: float
    layers: list[KmlpLayer]


def compute_feature_schema_hash(feature_names: Sequence[str]) -> int:
    """Compute deterministic 64-bit FNV-1a hash over newline-terminated feature names."""
    h = _FNV1A_OFFSET_BASIS
    for name in feature_names:
        for byte in name.encode("utf-8"):
            h = ((h ^ byte) * _FNV1A_PRIME) & _U64_MASK
        h = ((h ^ 0x0A) * _FNV1A_PRIME) & _U64_MASK
    return h


def _pad_to_64(buf: bytearray) -> None:
    rem = len(buf) % 64
    if rem != 0:
        buf.extend(b"\x00" * (64 - rem))


def _align_64(offset: int) -> int:
    rem = offset % 64
    return offset if rem == 0 else offset + (64 - rem)


def export_kmlp_v1(
    path: str | Path,
    model_kind: int,
    feature_schema_hash: int,
    layers: Sequence[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray]],
    temperature: float = 1.0,
) -> Path:
    """Serialize quantized layers into a 64-byte aligned KMLP v1 binary file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    buf = bytearray()
    buf.extend(
        _HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            int(model_kind),
            int(feature_schema_hash) & _U64_MASK,
            len(layers),
            float(temperature),
            0,
        )
    )
    for in_dim, out_dim, activation, has_residual, _, _, _ in layers:
        buf.extend(
            _LAYER_DESC_STRUCT.pack(
                int(in_dim),
                int(out_dim),
                int(activation),
                int(has_residual),
            )
        )
    _pad_to_64(buf)

    for in_dim, out_dim, _, _, scales, biases, weights_i8 in layers:
        scales_f32 = np.ascontiguousarray(scales, dtype="<f4")
        biases_f32 = np.ascontiguousarray(biases, dtype="<f4")
        weights_arr = np.ascontiguousarray(weights_i8, dtype=np.int8).reshape(out_dim, in_dim)
        if scales_f32.shape != (out_dim,) or biases_f32.shape != (out_dim,):
            raise ValueError(f"Expected scale/bias shape ({out_dim},), got {scales_f32.shape}")
        buf.extend(scales_f32.tobytes())
        _pad_to_64(buf)
        buf.extend(biases_f32.tobytes())
        _pad_to_64(buf)
        buf.extend(weights_arr.tobytes())
        _pad_to_64(buf)

    out_path.write_bytes(bytes(buf))
    return out_path


def read_kmlp_v1(path: str | Path) -> KmlpArtifact:
    """Read and validate a KMLP v1 binary file."""
    data = Path(path).read_bytes()
    if len(data) < _HEADER_STRUCT.size:
        raise ValueError("File smaller than 32-byte KMLP header")
    magic, version, model_kind, schema_hash, num_layers, temperature, reserved = (
        _HEADER_STRUCT.unpack_from(data, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"Unsupported KMLP version: {version}")
    if reserved != 0:
        raise ValueError(f"Non-zero reserved header field: {reserved}")

    offset = _HEADER_STRUCT.size
    descriptors: list[tuple[int, int, int, int]] = []
    for _ in range(num_layers):
        descriptors.append(_LAYER_DESC_STRUCT.unpack_from(data, offset))
        offset += _LAYER_DESC_STRUCT.size
    offset = _align_64(offset)

    decoded_layers: list[KmlpLayer] = []
    for in_dim, out_dim, activation, has_residual in descriptors:
        scales_bytes = out_dim * 4
        biases_bytes = out_dim * 4
        weights_bytes = out_dim * in_dim

        scales = np.frombuffer(data, dtype="<f4", count=out_dim, offset=offset).copy()
        offset = _align_64(offset + scales_bytes)
        biases = np.frombuffer(data, dtype="<f4", count=out_dim, offset=offset).copy()
        offset = _align_64(offset + biases_bytes)
        weights_i8 = np.frombuffer(
            data, dtype=np.int8, count=weights_bytes, offset=offset
        ).reshape(out_dim, in_dim).copy()
        offset = _align_64(offset + weights_bytes)

        decoded_layers.append(
            KmlpLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                activation=activation,
                has_residual=has_residual,
                weight_scales=scales,
                biases=biases,
                weights_i8=weights_i8,
            )
        )

    return KmlpArtifact(
        version=version,
        model_kind=model_kind,
        feature_schema_hash=schema_hash,
        temperature=float(temperature),
        layers=decoded_layers,
    )


def run_kmlp_inference(artifact: KmlpArtifact, x: np.ndarray) -> np.ndarray:
    """Run reference dequantized float32 forward pass on a KMLP artifact."""
    h = np.asarray(x, dtype=np.float32)
    for layer in artifact.layers:
        w = layer.weights_i8.astype(np.float32) * layer.weight_scales[:, None]
        out = h @ w.T + layer.biases[None, :]
        if layer.activation == ACT_LEAKY_RELU_0_1:
            out = np.where(out >= 0.0, out, 0.1 * out)
        if layer.has_residual:
            out = out + h
        h = out
    return h


def _run_smoke_test() -> None:
    from features.corner_features import CORNER_FEATURE_NAMES
    from features.profile_features import PROFILE_FEATURE_NAMES
    from models.qat_mlp import build_corner_mlp, build_profile_mlp

    corner = build_corner_mlp(dropout=0.0, qat_enabled=True)
    corner.eval()
    corner_path = export_kmlp_v1(
        path=Path("artifacts/corner_mlp.bin"),
        model_kind=MODEL_KIND_CORNER,
        feature_schema_hash=compute_feature_schema_hash(CORNER_FEATURE_NAMES),
        layers=corner.export_quantized_layers(),
        temperature=1.0,
    )
    corner_read = read_kmlp_v1(corner_path)

    profile = build_profile_mlp(dropout=0.0, qat_enabled=True)
    profile.eval()
    profile_path = export_kmlp_v1(
        path=Path("artifacts/profile_mlp.bin"),
        model_kind=MODEL_KIND_PROFILE,
        feature_schema_hash=compute_feature_schema_hash(PROFILE_FEATURE_NAMES),
        layers=profile.export_quantized_layers(),
        temperature=1.0,
    )
    profile_read = read_kmlp_v1(profile_path)

    print(
        f"Smoke test passed: {corner_path} ({corner_path.stat().st_size} bytes, "
        f"{len(corner_read.layers)} layers) | {profile_path} ({profile_path.stat().st_size} bytes, "
        f"{len(profile_read.layers)} layers)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KMLP v1 binary exporter CLI.")
    parser.add_argument("--smoke-test", action="store_true", help="Export and verify dummy models.")
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test()


if __name__ == "__main__":
    main()
