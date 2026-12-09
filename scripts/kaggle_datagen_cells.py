"""Cell definitions for Kaggle CPU shard-generation notebooks (01a/01b/01c)."""

from __future__ import annotations

_DATAGEN_CELL_1_TEMPLATE = """\
# Cell 1: Environment setup and dedicated shard range ({batch_tag}).
import os
import subprocess
import sys
from pathlib import Path

START_SHARD = {start_shard}
END_SHARD = {end_shard}
SAMPLES_PER_SHARD = 1000
TILE_SIZE = 256
DATASET_NAME = "{dataset_name}"

INPUT_ROOT = Path("/kaggle/input")
REPO_DIR = Path("/tmp/kurva-ml-lab")

wheels = sorted(
    p for p in INPUT_ROOT.rglob("*.whl")
    if "win" not in p.name.lower()
)
if wheels:
    for whl in wheels:
        print(f"Installing wheel: {{whl}}")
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

expected_shards = [f"shard-{{idx:06d}}.wds" for idx in range(START_SHARD, END_SHARD)]
assert len(expected_shards) == (END_SHARD - START_SHARD) == 10, (
    f"Expected 10 shards in batch, got {{len(expected_shards)}}"
)
print(
    f"Batch {batch_tag} -> target dataset '{{DATASET_NAME}}' | "
    f"range=[{{START_SHARD}}, {{END_SHARD}}) | "
    f"first={{expected_shards[0]}} last={{expected_shards[-1]}} | "
    f"cpus={{os.cpu_count()}}",
    flush=True,
)"""


def render_datagen_cell_1(
    start_shard: int, end_shard: int, batch_tag: str, dataset_name: str
) -> str:
    """Render Cell 1 with hardcoded shard range and batch metadata."""
    return _DATAGEN_CELL_1_TEMPLATE.format(
        start_shard=start_shard,
        end_shard=end_shard,
        batch_tag=batch_tag,
        dataset_name=dataset_name,
    )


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

expected_paths = [SHARD_OUT_DIR / f"shard-{idx:06d}.wds" for idx in shard_indices]
missing = [p.name for p in expected_paths if not p.exists()]
assert not missing, f"Missing expected .wds shards: {missing}"
print(f"Done. Verified {len(expected_paths)} .wds shards in {SHARD_OUT_DIR}.", flush=True)"""
