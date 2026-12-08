"""ONNX FP32 exporter with onnxruntime parity check and release manifest writer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION, SchemaMismatchError

from export.manifest import (
    CalibrationMetadata,
    ModelReleaseManifest,
    compute_sha256,
    write_manifest,
)


def export_fp32_onnx(
    model: nn.Module,
    output_dir: str | Path,
    schema_version: str = FEATURE_SCHEMA_VERSION,
    train_commit_sha: str = "0000000",
    sample_hw: tuple[int, int] = (128, 128),
    in_channels: int = 6,
    parity_atol: float = 1e-4,
) -> tuple[Path, Path, float]:
    """Export FP32 ONNX (opset 17), verify ORT parity <= 1e-4, and write manifest.json."""
    if schema_version != FEATURE_SCHEMA_VERSION:
        raise SchemaMismatchError(
            f"Expected schema {FEATURE_SCHEMA_VERSION}, got {schema_version}"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "backbone_fp32.onnx"
    manifest_path = out_dir / "manifest.json"

    model_cpu = model.to("cpu", dtype=torch.float32).eval()
    h, w = sample_hw
    dummy_x = torch.randn(1, in_channels, h, w, dtype=torch.float32)

    with torch.no_grad():
        torch_out = model_cpu(dummy_x).numpy()

    torch.onnx.export(
        model_cpu,
        (dummy_x,),
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        dynamo=False,
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["output"], {"input": dummy_x.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_abs_diff > parity_atol:
        raise RuntimeError(
            f"ONNXRuntime parity check failed: max_abs_diff={max_abs_diff:.6e} > {parity_atol}"
        )

    commit_sha = train_commit_sha if len(train_commit_sha) >= 7 else "0000000"
    manifest = ModelReleaseManifest(
        feature_schema_version=schema_version,
        training_commit_sha=commit_sha,
        backbone_fp32_filename=onnx_path.name,
        backbone_fp32_sha256=compute_sha256(onnx_path),
        backbone_int8_qdq_filename="backbone_int8_qdq.onnx",
        backbone_int8_qdq_sha256="0" * 64,
        calibration=CalibrationMetadata(num_calibration_samples=16),
    )
    write_manifest(manifest, manifest_path)
    return onnx_path, manifest_path, max_abs_diff
