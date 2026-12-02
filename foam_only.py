#!/usr/bin/env python3
"""Cut the foam out of each image: everything that is not foam becomes transparent (or black).

The foam is found the same way as in the other scripts (segmentation_score.foam_region with
to_edge=True): inside the jig's plastic walls when there is a printed jig in the picture, otherwise
by its texture. Needs the segmentation of each image, since whole cells are kept or dropped.

For every image/segmentation pair it writes, into the output folder (default: foam_only/ next to
the images):
  <name>_foam.png       the image, foam only, cropped to the foam (transparent outside it)
  <name>_foam_seg.png   the segmentation cut the same way (white outside the foam)
  <name>_foam_mask.png  the foam mask itself (white = foam), full image size

Examples:
  python foam_only.py segmentation_test
  python foam_only.py segmentation_test --black --pad 20
  python foam_only.py --files image.png image_seg.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from cell_analysis import _read_on_white
from segmentation_score import cell_labels, foam_region, read_gray

SEG_SUFFIXES = ("_seg", "_segmentation", "_segmented")


def pairs_in(folder: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for img in sorted(folder.glob("*.png")):
        if any(img.stem.endswith(s) for s in SEG_SUFFIXES) or img.stem.endswith(("_foam", "_foam_mask")):
            continue
        for s in SEG_SUFFIXES:
            seg = img.with_name(img.stem + s + ".png")
            if seg.exists():
                pairs.append((img, seg))
                break
    return pairs


def cut(img_path: Path, seg_path: Path, out: Path, black: bool, pad: int) -> None:
    image = _read_on_white(img_path)
    seg = read_gray(seg_path)
    if seg.shape != image.shape[:2]:
        print(f"{img_path.name}: segmentation size differs, skipped")
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foam = foam_region(gray, cell_labels(seg), to_edge=True)
    ys, xs = np.nonzero(foam)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, foam.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, foam.shape[1])
    m = foam[y0:y1, x0:x1]

    crop = image[y0:y1, x0:x1].copy()
    if black:
        crop[~m] = 0
        result = crop
    else:
        result = np.dstack([crop, (m * 255).astype(np.uint8)])  # BGRA, transparent outside the foam
    seg_crop = seg[y0:y1, x0:x1].copy()
    seg_crop[~m] = 255

    stem = img_path.stem
    cv2.imencode(".png", result)[1].tofile(str(out / f"{stem}_foam.png"))
    cv2.imencode(".png", seg_crop)[1].tofile(str(out / f"{stem}_foam_seg.png"))
    cv2.imencode(".png", (foam * 255).astype(np.uint8))[1].tofile(str(out / f"{stem}_foam_mask.png"))
    print(f"{img_path.name}: foam {100 * foam.mean():.0f}% of the image, cropped to {x1 - x0} x {y1 - y0} px "
          f"(offset {x0}, {y0})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", help="folder with image.png + image_seg.png pairs")
    ap.add_argument("--files", type=Path, nargs="+", metavar="FILE", help="IMAGE SEG IMAGE SEG ... instead")
    ap.add_argument("-o", "--out", type=Path, default=None, help="output folder (default: foam_only/ next to them)")
    ap.add_argument("--black", action="store_true", help="black outside the foam instead of transparent")
    ap.add_argument("--pad", type=int, default=0, help="extra pixels kept around the foam when cropping")
    ap.add_argument("--match", default="", help="only images whose name contains this text")
    args = ap.parse_args()

    if args.files:
        if len(args.files) % 2:
            raise SystemExit("--files takes pairs: IMAGE SEGMENTATION ...")
        pairs = list(zip(args.files[::2], args.files[1::2]))
        base = args.files[0].parent
    elif args.folder:
        pairs = pairs_in(args.folder)
        base = args.folder
    else:
        raise SystemExit("give a folder or --files")
    pairs = [p for p in pairs if args.match in p[0].name]
    if not pairs:
        raise SystemExit("no image/segmentation pairs found")
    out = args.out or base / "foam_only"
    out.mkdir(parents=True, exist_ok=True)
    for img, seg in pairs:
        try:
            cut(img, seg, out, args.black, args.pad)
        except Exception as exc:
            print(f"{img.name}: FAILED ({exc})")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
