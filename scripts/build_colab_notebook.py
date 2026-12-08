"""Generate the Google Colab L4 Phase 3 training & smoke-test notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CELL_1 = """\
# Cell 1: Mount Google Drive, inspect GPU (L4 BF16), and select run mode.
import os

from google.colab import drive

drive.mount("/content/drive", force_remount=False)
DRIVE_ROOT = "/content/drive/MyDrive/kurva_v3"
for sub in ("shards", "checkpoints", "exports", "wheels"):
    os.makedirs(f"{DRIVE_ROOT}/{sub}", exist_ok=True)

RUN_MODE = "smoke_test"  # Switch to "full_train" after smoke test passes.
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"""

CELL_2 = """\
# Cell 2: Install kurva-core wheel (if staged on Drive) and kurva-ml-lab.
import glob
import subprocess

wheels = sorted(glob.glob(f"{DRIVE_ROOT}/wheels/*.whl"))
if wheels:
    subprocess.check_call(["pip", "install", "--quiet", *wheels])
else:
    subprocess.check_call(["pip", "install", "--quiet", "git+https://github.com/annaqibz01/kurva-python-lab.git"])

subprocess.check_call(["pip", "install", "--quiet", "--no-build-isolation", "-e", "."])"""

CELL_3 = """\
# Cell 3: Stage WebDataset .tar shards to local NVMe /content/cache/shards.
from pathlib import Path

from data_engine.shard_builder import build_webdataset_shards
from models.trainer import stage_shards_to_nvme

SHARD_DIR = Path(f"{DRIVE_ROOT}/shards")
CACHE_DIR = Path("/content/cache/shards")
if RUN_MODE == "smoke_test" and not list(SHARD_DIR.glob("*.tar")):
    build_webdataset_shards(CACHE_DIR, num_samples=32, samples_per_shard=32, size=128)
else:
    stage_shards_to_nvme(SHARD_DIR, CACHE_DIR)
print("Cached shards:", [p.name for p in sorted(CACHE_DIR.glob("*.tar"))])"""

CELL_4 = """\
# Cell 4: Run smoke test or full L4 BF16 training with atomic resume.
if RUN_MODE == "smoke_test":
    !python -u -m kurva_ml_lab.models.trainer \\
        --smoke-test \\
        --shard-dir /content/cache/shards \\
        --cache-dir /content/cache/shards \\
        --ckpt-dir /content/drive/MyDrive/kurva_v3/checkpoints \\
        --export-dir /content/drive/MyDrive/kurva_v3/exports
else:
    !python -u -m kurva_ml_lab.models.trainer \\
        --resume --pretrained --max-steps 5000 --batch-size 16 --tile-size 256 \\
        --shard-dir /content/drive/MyDrive/kurva_v3/shards \\
        --cache-dir /content/cache/shards \\
        --ckpt-dir /content/drive/MyDrive/kurva_v3/checkpoints \\
        --export-dir /content/drive/MyDrive/kurva_v3/exports"""

CELL_5 = """\
# Cell 5: Verify exported backbone_fp32.onnx and manifest.json against kurva_core.
from pathlib import Path

import onnxruntime as ort
from kurva_core.fields.schema import FEATURE_SCHEMA_VERSION, FIELD_NUM_CHANNELS, FieldTensorSpec

from export.manifest import load_manifest

export_dir = Path(f"{DRIVE_ROOT}/exports")
manifest = load_manifest(export_dir / "manifest.json")
assert manifest.feature_schema_version == FEATURE_SCHEMA_VERSION
sess = ort.InferenceSession(str(export_dir / manifest.backbone_fp32_filename))
print(
    "Verified ONNX:",
    manifest.backbone_fp32_filename,
    "channels:",
    FIELD_NUM_CHANNELS,
    "spec:",
    FieldTensorSpec(128, 128),
)"""


def build_notebook(output_path: Path) -> Path:
    """Build and write the Phase 3 Colab L4 notebook."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = new_notebook(
        cells=[
            new_markdown_cell("# Kurva v3.1 Phase 3: Colab L4 Training & Smoke Test"),
            new_code_cell(CELL_1),
            new_code_cell(CELL_2),
            new_code_cell(CELL_3),
            new_code_cell(CELL_4),
            new_code_cell(CELL_5),
        ],
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    nbformat.write(nb, str(output_path))
    return output_path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    out = build_notebook(repo_root / "notebooks" / "kurva_v3_phase3_l4.ipynb")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
