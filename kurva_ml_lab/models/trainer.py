"""CLI entrypoint bridge for `python -m kurva_ml_lab.models.trainer`."""

from __future__ import annotations

from models.trainer import main, train_kurva_perception

__all__ = ["main", "train_kurva_perception"]

if __name__ == "__main__":
    raise SystemExit(main())
