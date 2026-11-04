#!/usr/bin/env python3
"""Rewrite image paths in dataset split files to a local data root.

The released split files may contain absolute paths from the authors' server.
This script keeps the path suffix starting from the first ``rgb`` or ``depth``
directory and prefixes it with ``--data-root``.

Examples:
    # Write train.local.txt, val.local.txt and test.local.txt
    python scripts/rewrite_split_paths.py \
        --split-dir data/700x700 \
        --data-root data/700x700

    # Rewrite the files in place, keeping .bak backups
    python scripts/rewrite_split_paths.py \
        --split-dir data/700x700 \
        --data-root data/700x700 \
        --inplace
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SPLITS = ("train", "val", "test")
IMAGE_DIRS = ("rgb", "depth")


def relocate(path_value: str, data_root: Path, split: str) -> str:
    """Return a path under ``data_root`` while preserving the rgb/depth suffix."""
    normalized = path_value.replace("\\", "/")
    parts = Path(normalized).parts

    for image_dir in IMAGE_DIRS:
        if image_dir not in parts:
            continue

        index = parts.index(image_dir)
        if index > 0 and parts[index - 1] in SPLITS:
            suffix = parts[index - 1 :]
        else:
            suffix = (split, *parts[index:])
        return str(data_root.joinpath(*suffix))

    return path_value


def rewrite_split(path: Path, data_root: Path, inplace: bool) -> Path:
    split = path.stem
    lines = path.read_text(encoding="utf-8").splitlines()
    rewritten = []

    for line in lines:
        if not line.strip():
            rewritten.append(line)
            continue

        fields = line.split(",")
        if len(fields) >= 2:
            fields[0] = relocate(fields[0], data_root, split)
            fields[1] = relocate(fields[1], data_root, split)
        rewritten.append(",".join(fields))

    if inplace:
        backup = path.with_name(path.name + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)
        target = path
    else:
        target = path.with_name(f"{path.stem}.local.txt")

    target.write_text("\n".join(rewritten) + ("\n" if lines else ""), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/700x700"))
    parser.add_argument("--data-root", type=Path, default=Path("data/700x700"))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS))
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite the split files and keep a .bak backup.",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    for split in args.splits:
        split_path = args.split_dir / f"{split}.txt"
        if not split_path.exists():
            print(f"[skip] {split_path} not found")
            continue
        target = rewrite_split(split_path, data_root, args.inplace)
        print(f"[ok] {split_path} -> {target}")


if __name__ == "__main__":
    main()
