"""Reconstruct local artwork into layered projects and a comparison report."""

import argparse
import json
import re
from pathlib import Path

import cv2 as cv
from moe_loop import run_moe
from moe_report import export_html
from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--line",
        type=Path,
        help="Aligned black-on-white ink map for one image; skips PyTorch",
    )
    parser.add_argument(
        "--budget", default="auto", help="Global operation budget or auto"
    )
    parser.add_argument("--focus", type=int, help="Extra local operation budget")
    parser.add_argument(
        "--audit", action="store_true", help="Review and undo harmful operations"
    )
    parser.add_argument("--dynamic-router", action="store_true")
    parser.add_argument("--no-bristle", action="store_true")
    parser.add_argument("--no-clean-line", action="store_true")
    args = parser.parse_args()
    if args.line and len(args.images) != 1:
        parser.error("--line requires exactly one image")
    if args.budget != "auto" and (not args.budget.isdecimal() or int(args.budget) < 1):
        parser.error("--budget must be auto or a positive integer")
    if args.focus is not None and args.focus < 0:
        parser.error("--focus must be nonnegative")
    root = args.out
    if root.exists():
        parser.error("Choose a new output directory")
    samples = {}
    for i, path in enumerate(args.images, 1):
        if not path.is_file():
            parser.error(f"Image not found: {path}")
        with Image.open(path) as image:
            size = ImageOps.exif_transpose(image).size
        if min(size) < 64 or max(size) > 4096:
            parser.error(f"{path}: each side must be 64..4096 pixels")
        if args.line:
            with Image.open(args.line) as ink:
                if ImageOps.exif_transpose(ink).size != size:
                    parser.error("--line must match input dimensions")
        key = path.stem
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key):
            key = f"image-{i}"
        if key.lower() in {k.lower() for k in samples}:
            parser.error(f"Duplicate output name: {key}")
        samples[key] = (path, path.stem, f"{size[0]} × {size[1]}")
    cv.setNumThreads(2)
    root.mkdir(parents=True)
    rows = []
    for key, (path, _, _) in samples.items():
        row = run_moe(
            path,
            root,
            key,
            budget=args.budget,
            focus_budget=args.focus,
            line_override=args.line,
            line_cache=root / "line-cache",
            clean_line=not args.no_clean_line,
            dynamic_router=args.dynamic_router,
            allow_bristle=not args.no_bristle,
            audit_review=args.audit,
        )
        rows.append(row)
        print(
            f"{key}: {row['base_mode']} | {row['total_ops']} ops | MAE {row['flat_mae']} -> {row['final_mae']} | {row['seconds']}s",
            flush=True,
        )
        (root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        export_html(root, rows, samples, budget=args.budget)


if __name__ == "__main__":
    main()
