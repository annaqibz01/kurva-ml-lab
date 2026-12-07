"""Commercial-clean open-source corpus harvester for Google Fonts, Noto Emoji, and Lucide SVGs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.request
import zipfile

_USER_AGENT = "kurva-ml-lab-corpus-harvester/1.0"
_FONTS_TREE_URL = "https://api.github.com/repos/google/fonts/git/trees/main?recursive=1"
_FONTS_RAW_BASE = "https://raw.githubusercontent.com/google/fonts/main/"
_LUCIDE_ZIP_URL = "https://github.com/lucide-icons/lucide/archive/refs/heads/main.zip"
_NOTO_CONTENTS_URL = "https://api.github.com/repos/googlefonts/noto-emoji/contents/2D/svg"
_NOTO_RAW_BASE = "https://raw.githubusercontent.com/googlefonts/noto-emoji/main/2D/svg/"


def _download_bytes(url: str, timeout: float = 30.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for _ in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _copy_windows_fonts(dest_dir: Path, max_fonts: int) -> int:
    win_fonts = Path("C:/Windows/Fonts")
    if not win_fonts.exists():
        return 0
    copied = 0
    for src in sorted(win_fonts.glob("*.ttf")):
        if copied >= max_fonts:
            break
        dst = dest_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        copied += 1
    return copied


def harvest_google_fonts(fonts_dir: Path, max_fonts: int = 400, workers: int = 12) -> int:
    """Download SIL OFL / Apache-2.0 fonts from google/fonts with Windows Fonts fallback."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    existing = list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.otf"))
    if len(existing) >= max_fonts:
        return len(existing[:max_fonts])

    try:
        tree_raw = _download_bytes(_FONTS_TREE_URL, timeout=45.0, retries=2)
        tree = json.loads(tree_raw.decode("utf-8")).get("tree", [])
        candidates = [
            item["path"]
            for item in tree
            if isinstance(item, dict)
            and item.get("type") == "blob"
            and (item["path"].startswith("ofl/") or item["path"].startswith("apache/"))
            and item["path"].lower().endswith((".ttf", ".otf"))
            and "/static/" not in item["path"].lower()
        ]
        # Sample evenly across families to span sans, serif, slab, mono, display, script
        if len(candidates) > max_fonts:
            step = len(candidates) / float(max_fonts)
            selected = [candidates[int(i * step)] for i in range(max_fonts)]
        else:
            selected = candidates

        def _fetch_one(rel_path: str) -> bool:
            name = rel_path.replace("/", "__")
            dst = fonts_dir / name
            if dst.exists() and dst.stat().st_size > 1024:
                return True
            try:
                data = _download_bytes(_FONTS_RAW_BASE + rel_path, timeout=20.0, retries=2)
                if len(data) > 1024:
                    dst.write_bytes(data)
                    return True
            except RuntimeError:
                return False
            return False

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_fetch_one, p) for p in selected]
            for fut in as_completed(futures):
                _ = fut.result()
    except Exception as exc:
        print(f"Google Fonts API fetch fallback ({exc}); checking C:/Windows/Fonts")
        _copy_windows_fonts(fonts_dir, max_fonts)

    total = len(list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.otf")))
    if total == 0:
        total = _copy_windows_fonts(fonts_dir, max_fonts)
    return total


def _extract_svgs_from_zip(
    zip_url: str,
    prefix_token: str,
    out_dir: Path,
    tag: str,
    limit: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob(f"{tag}_*.svg"))
    if len(existing) >= limit:
        return len(existing)

    raw_zip = _download_bytes(zip_url, timeout=90.0, retries=2)
    count = len(existing)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        members = [
            m for m in zf.namelist()
            if prefix_token in m and m.lower().endswith(".svg")
        ]
        if len(members) > limit:
            step = len(members) / float(limit)
            members = [members[int(i * step)] for i in range(limit)]
        for m in members:
            base = Path(m).name
            dst = out_dir / f"{tag}_{base}"
            if not dst.exists():
                data = zf.read(m)
                if len(data) > 32:
                    dst.write_bytes(data)
                    count += 1
            if count >= limit:
                break
    return count


def _fetch_noto_svgs_parallel(svgs_dir: Path, limit: int, workers: int = 16) -> int:
    existing = list(svgs_dir.glob("noto_*.svg"))
    if len(existing) >= limit:
        return len(existing)
    raw = _download_bytes(_NOTO_CONTENTS_URL, timeout=45.0, retries=2)
    items = json.loads(raw.decode("utf-8"))
    candidates = [
        item["name"]
        for item in items
        if isinstance(item, dict) and item.get("name", "").lower().endswith(".svg")
    ]
    if len(candidates) > limit:
        step = len(candidates) / float(limit)
        candidates = [candidates[int(i * step)] for i in range(limit)]

    def _fetch_one(fname: str) -> bool:
        dst = svgs_dir / f"noto_{fname}"
        if dst.exists() and dst.stat().st_size > 32:
            return True
        try:
            data = _download_bytes(_NOTO_RAW_BASE + fname, timeout=20.0, retries=2)
            if len(data) > 32:
                dst.write_bytes(data)
                return True
        except RuntimeError:
            return False
        return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_fetch_one, p) for p in candidates]):
            _ = fut.result()
    return len(list(svgs_dir.glob("noto_*.svg")))


def harvest_svgs(svgs_dir: Path, max_svgs: int = 2000) -> int:
    """Download Lucide (MIT/ISC) and Noto Emoji (SIL OFL) SVG assets."""
    svgs_dir.mkdir(parents=True, exist_ok=True)
    existing = list(svgs_dir.glob("*.svg"))
    if len(existing) >= max_svgs:
        return len(existing)

    half = max(1, max_svgs // 2)
    lucide_count = 0
    try:
        lucide_count = _extract_svgs_from_zip(_LUCIDE_ZIP_URL, "/icons/", svgs_dir, "lucide", half)
    except Exception as exc:
        print(f"Lucide SVG download warning: {exc}")
    try:
        _fetch_noto_svgs_parallel(svgs_dir, max_svgs - lucide_count)
    except Exception as exc:
        print(f"Noto Emoji SVG download warning: {exc}")
    return len(list(svgs_dir.glob("*.svg")))


def harvest_corpus(
    raw_dir: Path = Path("data/raw"),
    max_fonts: int = 400,
    max_svgs: int = 2000,
) -> dict[str, int]:
    """Harvest commercial-clean Google Fonts and open-source SVG icons/emoji."""
    fonts_dir = raw_dir / "fonts"
    svgs_dir = raw_dir / "svgs"
    font_count = harvest_google_fonts(fonts_dir, max_fonts=max_fonts)
    svg_count = harvest_svgs(svgs_dir, max_svgs=max_svgs)
    manifest = {"fonts": font_count, "svgs": svg_count}
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Corpus harvest complete: fonts={font_count}, svgs={svg_count}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest commercial-clean open-source fonts and SVGs.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-fonts", type=int, default=400)
    parser.add_argument("--max-svgs", type=int, default=2000)
    args = parser.parse_args()
    harvest_corpus(raw_dir=args.raw_dir, max_fonts=args.max_fonts, max_svgs=args.max_svgs)


if __name__ == "__main__":
    main()
