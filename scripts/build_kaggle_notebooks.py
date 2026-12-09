"""Generate separated Kaggle CPU datagen and T4x2 DDP training notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

try:
    from scripts.kaggle_datagen_cells import DATAGEN_CELL_1, DATAGEN_CELL_2
    from scripts.kaggle_train_cells import TRAIN_CELL_1, TRAIN_CELL_2, TRAIN_CELL_3
except ModuleNotFoundError:
    from kaggle_datagen_cells import DATAGEN_CELL_1, DATAGEN_CELL_2
    from kaggle_train_cells import TRAIN_CELL_1, TRAIN_CELL_2, TRAIN_CELL_3

_KERNELSPEC = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
}


def build_datagen_notebook(output_path: Path) -> Path:
    """Build notebooks/01_kurva_v3_datagen.ipynb (Kaggle CPU shard builder)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = new_notebook(
        cells=[
            new_markdown_cell("# Kurva v3.1 Phase 3: Kaggle CPU Shard Generator"),
            new_code_cell(DATAGEN_CELL_1),
            new_code_cell(DATAGEN_CELL_2),
        ],
        metadata=_KERNELSPEC,
    )
    nbformat.write(nb, str(output_path))
    return output_path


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


def build_all_notebooks(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate both Kaggle notebooks into output_dir (defaults to repo notebooks/)."""
    target_dir = output_dir or Path(__file__).resolve().parents[1] / "notebooks"
    nb_datagen = build_datagen_notebook(target_dir / "01_kurva_v3_datagen.ipynb")
    nb_train = build_train_notebook(target_dir / "02_kurva_v3_train.ipynb")
    return nb_datagen, nb_train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Kaggle Phase 3 notebooks")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    nb_a, nb_b = build_all_notebooks(args.output_dir)
    print(f"Wrote {nb_a}")
    print(f"Wrote {nb_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
