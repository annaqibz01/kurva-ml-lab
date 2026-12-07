# kurva-ml-lab

Training and binary export laboratory for Kurva's per-channel INT8 Quantization-Aware Training (QAT) MLPs (`Corner MLP` and `Profile MLP`) targeting the `KMLP` v1 runtime format.

## Virtual Environment Setup (CPU-Only PyTorch)

All dependencies are isolated inside `.venv` using the CPU-only PyTorch wheel index to avoid multi-gigabyte CUDA downloads:

```powershell
uv venv .venv --python 3.12 --quiet
.\.venv\Scripts\Activate.ps1
uv pip install --quiet numpy scipy pillow opencv-python-headless fonttools freetype-py pytest
uv pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
```

Verify the environment:

```powershell
.\.venv\Scripts\python.exe -c "import torch, numpy, scipy, cv2, fontTools, freetype; print('PyTorch:', torch.__version__, '| Device: CPU | Threads:', torch.get_num_threads())"
```

## Folder Architecture

- `data_factory/`: Synthetic contour generators and real-world degradation pipelines (FBCNN-A double-JPEG, subpixel phase-shift downsampling, alpha edge halo synthesis).
- `features/`: Canonical 36-feature Corner and 64-feature Profile extractors plus Rust parity verification.
- `models/`: Per-channel INT8 QAT Residual MLP architectures (`build_corner_mlp`, `build_profile_mlp`).
- `train/`: L-BFGS-B temperature scaling calibrator and CPU training entrypoints.
- `export/`: `KMLP` v1 little-endian 64-byte aligned binary exporter, reader, and smoke-test CLI.
- `tests/`: Unit tests for binary round-trip, QAT consistency, feature finiteness, and degradations.
- `data/`, `checkpoints/`, `artifacts/`: Untracked local workspace directories.

## Dataset Licensing Rules

- Allowed sources: `SIL OFL` fonts, `Apache-2.0` / `MIT` / `CC0` vector assets, and procedural synthetic contours.
- Strictly prohibited: Using outputs from Vectorizer.AI or any proprietary/non-permissive vectorizer as training data or distillation targets.

## Feature Parity Verification

Compare Python feature extraction against `kurva-eval dump-features` JSON output (`max_abs_diff < 1e-5`):

```powershell
.\.venv\Scripts\python.exe -m features.verify_parity --input path\to\dump_features.json
```

## KMLP v1 Binary Export Workflow

Run the smoke test to export bootstrap `artifacts/corner_mlp.bin` (~228 KB) and `artifacts/profile_mlp.bin` (~1.75 MB) and verify round-trip integrity:

```powershell
.\.venv\Scripts\python.exe -m export.kmlp_exporter --smoke-test
```

Train and export calibrated models:

```powershell
.\.venv\Scripts\python.exe -m train.train_corner --epochs 20 --output artifacts/corner_mlp.bin
.\.venv\Scripts\python.exe -m train.train_profile --epochs 20 --output artifacts/profile_mlp.bin
```
