"""Cell definitions for Kaggle CPU shard-generation notebook (01_kurva_v3_datagen.ipynb)."""

from __future__ import annotations

DATAGEN_CELL_1 = """\
# Cell 1: Environment setup and configurable shard range.
import os
import subprocess
import sys
from pathlib import Path

START_SHARD = 0
END_SHARD = 30
SAMPLES_PER_SHARD = 1000
TILE_SIZE = 256

INPUT_ROOT = Path("/kaggle/input")
REPO_DIR = Path("/tmp/kurva-ml-lab")

wheels = sorted(
    p for p in INPUT_ROOT.rglob("*.whl")
    if "win" not in p.name.lower()
)
if wheels:
    for whl in wheels:
        print(f"Installing wheel: {whl}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(whl)], check=True)
else:
    print("No Linux .whl found in /kaggle/input; installing kurva-core from GitHub.")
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
        sys.executable, "-m", "pip", "install", "-q",
        "webdataset", "zstandard", "resvg-py", "scipy", "numpy", "pillow", "pydantic",
    ],
    check=True,
)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

print(
    f"Configured shard range: [{START_SHARD}, {END_SHARD}) | "
    f"samples/shard={SAMPLES_PER_SHARD} | tile_size={TILE_SIZE} | cpus={os.cpu_count()}"
)"""

DATAGEN_CELL_2 = """\
# Cell 2: Deterministic parallel shard generation with atomic persistence.
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if "/tmp/kurva-ml-lab" not in sys.path:
    sys.path.insert(0, "/tmp/kurva-ml-lab")

from data_engine.shard_builder import build_webdataset_shards

SHARD_OUT_DIR = Path("/kaggle/working/shards")
SHARD_OUT_DIR.mkdir(parents=True, exist_ok=True)
MIN_VALID_SHARD_BYTES = 1_000_000


def _generate_one_shard(idx: int) -> str:
    target = SHARD_OUT_DIR / f"shard-{idx:06d}.wds"
    if target.exists() and target.stat().st_size > MIN_VALID_SHARD_BYTES:
        return f"SKIP {target.name} ({target.stat().st_size} bytes)"

    tmp_dir = Path(f"/tmp/shard_tmp_{idx:06d}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    base_seed = idx * SAMPLES_PER_SHARD
    build_webdataset_shards(
        tmp_dir,
        num_samples=SAMPLES_PER_SHARD,
        samples_per_shard=SAMPLES_PER_SHARD,
        size=TILE_SIZE,
        base_seed=base_seed,
    )
    built_wds = tmp_dir / "shard-000000.wds"
    tmp_target = SHARD_OUT_DIR / f"shard-{idx:06d}.wds.tmp"
    shutil.move(str(built_wds), str(tmp_target))
    os.replace(tmp_target, target)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return f"BUILT {target.name} ({target.stat().st_size} bytes, base_seed={base_seed})"


workers = max(1, os.cpu_count() or 4)
shard_indices = list(range(START_SHARD, END_SHARD))
print(f"Generating {len(shard_indices)} .wds shards across {workers} workers...", flush=True)

with ProcessPoolExecutor(max_workers=workers) as pool:
    futures = {pool.submit(_generate_one_shard, idx): idx for idx in shard_indices}
    for fut in as_completed(futures):
        print(fut.result(), flush=True)

wds_files = sorted(SHARD_OUT_DIR.glob("shard-*.wds"))
assert len(wds_files) == len(shard_indices), (
    f"Expected {len(shard_indices)} .wds shards in {SHARD_OUT_DIR}, found {len(wds_files)}"
)
print(f"Done. Total .wds shards in {SHARD_OUT_DIR}: {len(wds_files)}", flush=True)"""
