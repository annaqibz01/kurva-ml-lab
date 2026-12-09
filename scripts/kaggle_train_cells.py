"""Cell definitions for Kaggle GPU T4x2 DDP training notebook (02_kurva_v3_train.ipynb)."""

from __future__ import annotations

TRAIN_CELL_1 = """\
# Cell 1: Hardware verification, asset auto-discovery, and NVMe/tmp staging.
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

assert torch.cuda.is_available(), "CUDA is required for Kaggle T4x2 DDP training."
GPU_COUNT = torch.cuda.device_count()
for idx in range(GPU_COUNT):
    props = torch.cuda.get_device_properties(idx)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"GPU {idx}: {props.name} | VRAM={vram_gb:.2f} GB | SM={props.major}.{props.minor}")

INPUT_ROOT = Path("/kaggle/input")
CACHE_SHARDS = Path("/tmp/kurva_cache_shards")
WORK_ROOT = Path("/kaggle/working/kurva_v3")
CKPT_DIR = WORK_ROOT / "checkpoints"
EXPORT_DIR = WORK_ROOT / "exports"
REPO_DIR = Path("/tmp/kurva-ml-lab")

CACHE_SHARDS.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

wheels = sorted(p for p in INPUT_ROOT.rglob("*.whl") if "win" not in p.name.lower())
if wheels:
    for whl in wheels:
        print(f"Installing wheel: {whl}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(whl)], check=True)
else:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/annaqibz01/kurva-python-lab.git",
        ],
        check=True,
    )

if not REPO_DIR.exists():
    repo_url = "https://github.com/annaqibz01/kurva-ml-lab.git"
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO_DIR),
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "webdataset", "zstandard", "onnx", "onnxruntime", "timm", "kornia", "pydantic",
    ],
    check=True,
)

discovered_shards = sorted(INPUT_ROOT.rglob("shard-*.wds"))
if not discovered_shards:
    discovered_shards = sorted(INPUT_ROOT.rglob("shard-*.tar"))
assert discovered_shards, f"No shard-*.wds or shard-*.tar files found under {INPUT_ROOT}"
for src in discovered_shards:
    dst = CACHE_SHARDS / src.name
    if not dst.exists():
        os.symlink(src, dst)
staged_shards = list(CACHE_SHARDS.glob("shard-*.wds")) + list(CACHE_SHARDS.glob("shard-*.tar"))
print(f"Staged {len(staged_shards)} shard symlinks in {CACHE_SHARDS}", flush=True)

prior_ckpts = sorted(INPUT_ROOT.rglob("ckpt_latest.pt"))
if prior_ckpts:
    shutil.copy2(prior_ckpts[-1], CKPT_DIR / "ckpt_latest.pt")
    print(f"Restored checkpoint for resume: {prior_ckpts[-1]}")

PER_GPU_BATCH = 12
print(
    f"Auto-selected per-GPU micro-batch={PER_GPU_BATCH} | "
    f"effective_global_batch={PER_GPU_BATCH * GPU_COUNT}"
)"""

TRAIN_CELL_2 = """\
# Cell 2: Multi-GPU DDP training execution via torchrun.
import os
import subprocess

env = os.environ.copy()
env.update(
    {
        "PYTHONUNBUFFERED": "1",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_IB_DISABLE": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    }
)
os.environ.update(env)

cmd = [
    "torchrun",
    "--standalone",
    f"--nproc_per_node={GPU_COUNT}",
    "-m",
    "kurva_ml_lab.models.trainer",
    "--resume",
    "--pretrained",
    "--max-steps",
    "5000",
    "--batch-size",
    str(PER_GPU_BATCH),
    "--tile-size",
    "256",
    "--shard-dir",
    "/tmp/kurva_cache_shards",
    "--cache-dir",
    "/tmp/kurva_cache_shards",
    "--ckpt-dir",
    "/kaggle/working/kurva_v3/checkpoints",
    "--export-dir",
    "/kaggle/working/kurva_v3/exports",
]
print("Launching:", " ".join(cmd), flush=True)
subprocess.run(cmd, env=env, check=True)"""

TRAIN_CELL_3 = """\
# Cell 3: ONNX schema parity check and release zip packaging.
import json
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION, FIELD_NUM_CHANNELS

manifest_path = Path("/kaggle/working/kurva_v3/exports/manifest.json")
onnx_path = Path("/kaggle/working/kurva_v3/exports/backbone_fp32.onnx")

assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
assert onnx_path.exists(), f"Missing ONNX model: {onnx_path}"

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["feature_schema_version"] == FEATURE_SCHEMA_VERSION, (
    f"Schema mismatch: {manifest['feature_schema_version']} != {FEATURE_SCHEMA_VERSION}"
)
assert FIELD_NUM_CHANNELS == 11, f"Unexpected FIELD_NUM_CHANNELS: {FIELD_NUM_CHANNELS}"
assert manifest["output_channels"] == FIELD_NUM_CHANNELS, (
    f"Channel mismatch: {manifest['output_channels']} != {FIELD_NUM_CHANNELS}"
)

sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
dummy = np.zeros((1, 6, 256, 256), dtype=np.float32)
outputs = sess.run(None, {sess.get_inputs()[0].name: dummy})
assert outputs[0].shape == (1, 11, 256, 256), f"Unexpected ONNX output shape: {outputs[0].shape}"
print(f"ONNX parity verified: schema={FEATURE_SCHEMA_VERSION}, output={outputs[0].shape}")

release_zip = Path("/kaggle/working/kurva_v3_release.zip")
work_root = Path("/kaggle/working/kurva_v3")
with zipfile.ZipFile(release_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for folder in ("exports", "checkpoints"):
        base = work_root / folder
        if base.exists():
            for file_path in sorted(base.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=str(file_path.relative_to(work_root)))

print(f"Release archive ready: {release_zip} ({release_zip.stat().st_size} bytes)")"""
