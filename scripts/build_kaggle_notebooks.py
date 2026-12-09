"""Generate separated Kaggle CPU datagen (01a/01b/01c) and T4x2 DDP train notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

try:
    from scripts.kaggle_datagen_cells import DATAGEN_CELL_2, render_datagen_cell_1
    from scripts.kaggle_train_cells import TRAIN_CELL_1, TRAIN_CELL_2, TRAIN_CELL_3
except ModuleNotFoundError:
    from kaggle_datagen_cells import DATAGEN_CELL_2, render_datagen_cell_1
    from kaggle_train_cells import TRAIN_CELL_1, TRAIN_CELL_2, TRAIN_CELL_3

_KERNELSPEC = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
}

DATAGEN_BATCHES: tuple[tuple[int, int, str, str, str], ...] = (
    (0, 10, "01a", "kurva-v3-wds-01", "01a_kurva_v3_datagen_00_10.ipynb"),
    (10, 20, "01b", "kurva-v3-wds-02", "01b_kurva_v3_datagen_10_20.ipynb"),
    (20, 30, "01c", "kurva-v3-wds-03", "01c_kurva_v3_datagen_20_30.ipynb"),
)


def build_datagen_notebook(
    start_shard: int,
    end_shard: int,
    batch_tag: str,
    dataset_name: str = "",
) -> nbformat.NotebookNode:
    """Build a parameterized Kaggle CPU datagen NotebookNode for a shard range."""
    num_samples = (end_shard - start_shard) * 1000
    seed_start = start_shard * 1000
    seed_end = (end_shard - 1) * 1000
    target_ds = dataset_name or f"kurva-v3-wds-{batch_tag}"
    header = (
        f"# Kurva v3.1 Phase 3: Kaggle CPU Shard Generator ({batch_tag})\n\n"
        f"Batch {batch_tag}: Shards {start_shard:02d}..{end_shard:02d} "
        f"({num_samples:,} samples, base_seed {seed_start}..{seed_end}) | "
        f"Target Kaggle Dataset: `{target_ds}`"
    )
    return new_notebook(
        cells=[
            new_markdown_cell(header),
            new_code_cell(
                render_datagen_cell_1(start_shard, end_shard, batch_tag, target_ds)
            ),
            new_code_cell(DATAGEN_CELL_2),
        ],
        metadata=_KERNELSPEC,
    )


def build_train_notebook(output_path: Path) -> Path:
    """Build notebooks/02_kurva_v3_train.ipynb (Kaggle GPU T4x2 DDP trainer)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = new_notebook(
        cells=[
            new_markdown_cell("# Kurva v3.1 Phase 3: Kaggle GPU T4x2 DDP Training & Export"),
            new_code_cell(TRAIN_CELL_1),
            new_code_cell(TRAIN_CELL_2),
            new_code_cell(TRAIN_CELL_3),
        ],
        metadata=_KERNELSPEC,
    )
    nbformat.write(nb, str(output_path))
    return output_path


def build_all_notebooks(output_dir: Path | None = None) -> list[Path]:
    """Generate 01a/01b/01c datagen notebooks and 02 train notebook into output_dir."""
    target_dir = output_dir or Path(__file__).resolve().parents[1] / "notebooks"
    target_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for start_shard, end_shard, batch_tag, dataset_name, filename in DATAGEN_BATCHES:
        nb = build_datagen_notebook(start_shard, end_shard, batch_tag, dataset_name)
        out_path = target_dir / filename
        nbformat.write(nb, str(out_path))
        generated.append(out_path)
    generated.append(build_train_notebook(target_dir / "02_kurva_v3_train.ipynb"))
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Kaggle Phase 3 notebooks")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    for out_path in build_all_notebooks(args.output_dir):
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
