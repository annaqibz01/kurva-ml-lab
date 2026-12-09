"""WebDataset Zstd shard builder and local streaming reader for Kurva v3.1."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.contracts import (
    WebDatasetShardSpec,
    pack_field_tensor_zstd,
    unpack_field_tensor_zstd,
)
from data_engine.svg_generator import generate_stratified_sample


def _encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def build_webdataset_shards(
    output_dir: str | Path,
    num_samples: int,
    samples_per_shard: int = 1000,
    size: int = 256,
    base_seed: int = 0,
) -> Path:
    """Generate stratified SVG samples and pack sequential .tar shards + manifest."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    spec = WebDatasetShardSpec(
        tile_height=size,
        tile_width=size,
        samples_per_shard=samples_per_shard,
    )

    shard_entries: list[dict[str, object]] = []
    num_shards = max(1, (num_samples + samples_per_shard - 1) // samples_per_shard)
    sample_idx = 0

    for shard_idx in range(num_shards):
        shard_name = f"shard-{shard_idx:06d}.wds"
        shard_path = out_path / shard_name
        count_in_shard = 0
        if shard_path.exists() and shard_path.stat().st_size > 1_000_000:
            count_in_shard = min(samples_per_shard, num_samples - sample_idx)
            sample_idx += count_in_shard
        else:
            tmp_path = out_path / f"{shard_name}.tmp"
            with tarfile.open(tmp_path, "w") as tar:
                while sample_idx < num_samples and count_in_shard < samples_per_shard:
                    sample = generate_stratified_sample(seed=base_seed + sample_idx, size=size)
                    key = f"{sample_idx:08d}"
                    _add_tar_bytes(tar, f"{key}.svg", sample.svg_text.encode("utf-8"))
                    _add_tar_bytes(tar, f"{key}.png", _encode_png(sample.clean_srgb))
                    _add_tar_bytes(tar, f"{key}.gt.zst", pack_field_tensor_zstd(sample.gt_tensor))
                    _add_tar_bytes(
                        tar,
                        f"{key}.json",
                        json.dumps(sample.metadata, sort_keys=True).encode("utf-8"),
                    )
                    sample_idx += 1
                    count_in_shard += 1
            os.replace(tmp_path, shard_path)

        digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
        shard_entries.append(
            {
                "filename": shard_name,
                "num_samples": count_in_shard,
                "size_bytes": shard_path.stat().st_size,
                "sha256": digest,
            }
        )

    manifest = {
        "feature_schema_version": spec.feature_schema_version,
        "tile_height": size,
        "tile_width": size,
        "total_samples": num_samples,
        "shards": shard_entries,
    }
    manifest_path = out_path / "shard_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def iter_webdataset_shards(
    shard_paths: list[str | Path],
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stream decoded (clean_srgb uint8, gt_tensor float16) pairs from .tar shards."""
    for raw_path in shard_paths:
        shard_path = Path(raw_path)
        grouped: dict[str, dict[str, bytes]] = {}
        with tarfile.open(shard_path, "r") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                name = member.name
                if name.endswith(".gt.zst"):
                    key, ext = name[:-7], "gt.zst"
                elif "." in name:
                    key, ext = name.rsplit(".", 1)
                else:
                    continue
                grouped.setdefault(key, {})[ext] = extracted.read()

        for key in sorted(grouped.keys()):
            item = grouped[key]
            if "png" not in item or "gt.zst" not in item:
                continue
            img = np.asarray(
                Image.open(io.BytesIO(item["png"])).convert("RGB"), dtype=np.uint8
            )
            h, w, _ = img.shape
            gt = unpack_field_tensor_zstd(item["gt.zst"], height=h, width=w)
            yield img, gt
