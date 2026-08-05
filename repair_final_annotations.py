# patches up the coco files already sitting in data/final, in place. the scripts
# under datasets/ are fixed but that only lands on a full re-download and re-split,
# and all of this is fixable from what we already have on disk
# usage: python repair_final_annotations.py --dry-run

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from datasets.utils.coco import DUPLICATE_BOX_IOU, bbox_iou  # noqa: E402

FINAL = ROOT / "data" / "final"


def load(split):
    path = FINAL / split / "annotations_coco.json"
    if not path.exists():
        return None, None
    with open(path) as f:
        return path, json.load(f)


def save(path, coco):
    # keep a .bak from the first time we touch a file, later runs don't overwrite it
    backup = path.with_suffix(".json.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    with open(path, "w") as f:
        json.dump(coco, f)


# the viame_fishtrack val records put a relative path in "file_name" instead of just
# the basename, so a loader joining it onto the images dir doubles up the prefix and
# can't open anything. cut everything back down to the basename
def fix_file_names(split, dry_run):
    path, coco = load(split)
    if coco is None:
        print(f"[skip] {split}: not built")
        return

    images_dir = FINAL / split / "JPEGImages"
    fixed, unresolved = 0, 0
    for image in coco["images"]:
        name = image["file_name"]
        if "/" in name or "\\" in name:
            basename = Path(name.replace("\\", "/")).name
            if not (images_dir / basename).exists(): # don't point it at something that isn't there
                unresolved += 1
                continue
            image["file_name"] = basename
            fixed += 1

    missing = sum(
        1 for image in coco["images"] if not (images_dir / image["file_name"]).exists()
    )
    print(f"[{split}] file_names fixed: {fixed}, "
          f"still can't find: {missing} of {len(coco['images'])}")
    if fixed and not dry_run:
        save(path, coco)


# deep_vision has width/height = null. most coco loaders divide by those to
# normalize the boxes and blow up on None, so read the real size off the files
def fix_dimensions(split, dry_run):
    path, coco = load(split)
    if coco is None:
        print(f"[skip] {split}: not built")
        return

    images_dir = FINAL / split / "JPEGImages"
    filled, failed = 0, 0
    for image in coco["images"]:
        if image.get("width") and image.get("height"):
            continue
        image_path = images_dir / image["file_name"]
        try:
            with Image.open(image_path) as handle:
                image["width"], image["height"] = handle.size
            filled += 1
        except Exception as error:
            print(f"    couldn't read a size out of {image_path}: {error}")
            failed += 1

    remaining = sum(
        1 for image in coco["images"] if not (image.get("width") and image.get("height"))
    )
    print(f"[{split}] dimensions filled in: {filled}, still missing: {remaining} "
          f"of {len(coco['images'])}")
    if filled and not dry_run:
        save(path, coco)


# fishtrac came out of a DETRAC export where (X, Y) is the center of the bottom edge,
# but the converter read it as the top left corner, so every box sits down and to the
# right of its fish. move them back with x - w/2, y - h
def fix_bbox_origin(split, dry_run):
    path, coco = load(split)
    if coco is None:
        print(f"[skip] {split}: not built")
        return
    # a marker in the json stops a second run from shifting every box again
    if coco.get("bbox_origin_repaired"):
        print(f"[{split}] already moved these, skipping")
        return

    moved = 0
    for annotation in coco["annotations"]:
        x, y, w, h = (float(v) for v in annotation["bbox"][:4])
        annotation["bbox"] = [x - w / 2.0, y - h, w, h]
        moved += 1
    coco["bbox_origin_repaired"] = True

    print(f"[{split}] boxes moved: {moved}")
    if moved and not dry_run:
        save(path, coco)


# a box repeating an earlier box on the same image at IoU > 0.9 is one animal
# annotated twice, not two fish. same dedupe compress_annotations_to_single_category
# does, so an old data/final ends up matching what a rebuild would give us
def drop_duplicate_boxes(split, dry_run):
    path, coco = load(split)
    if coco is None:
        print(f"[skip] {split}: not built")
        return

    kept_by_image = defaultdict(list)
    kept_annotations = []
    dropped = 0
    for annotation in coco["annotations"]:
        bbox = [float(v) for v in annotation["bbox"][:4]]
        kept_for_image = kept_by_image[annotation["image_id"]]
        if any(bbox_iou(bbox, other) > DUPLICATE_BOX_IOU for other in kept_for_image):
            dropped += 1
            continue
        kept_for_image.append(bbox)
        kept_annotations.append(annotation)

    print(f"[{split}] duplicate boxes dropped: {dropped}, "
          f"kept {len(kept_annotations)} of {len(coco['annotations'])}")
    if dropped and not dry_run:
        coco["annotations"] = kept_annotations
        save(path, coco)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would change without writing anything")
    ap.add_argument("--checks", nargs="*",
                    default=["file_names", "dimensions", "bbox_origin", "duplicates"],
                    choices=["file_names", "dimensions", "bbox_origin", "duplicates"])
    args = ap.parse_args()

    if "file_names" in args.checks:
        print("=== viame_fishtrack: file_name -> basename ===")
        for split in ("viame_fishtrack_train", "viame_fishtrack_val"):
            fix_file_names(split, args.dry_run)

    if "dimensions" in args.checks:
        print("\n=== deep_vision: fill null width/height ===")
        for split in ("deep_vision_train", "deep_vision_val"):
            fix_dimensions(split, args.dry_run)

    if "bbox_origin" in args.checks:
        print("\n=== fishtrac: center-bottom boxes back to top-left ===")
        for split in ("fishtrac_train", "fishtrac_val"):
            fix_bbox_origin(split, args.dry_run)

    if "duplicates" in args.checks:
        print("\n=== all splits: drop duplicate boxes (IoU > 0.9) ===")
        for split_dir in sorted(p for p in FINAL.iterdir() if p.is_dir()):
            drop_duplicate_boxes(split_dir.name, args.dry_run)

    if args.dry_run:
        print("\ndry run, nothing written")


if __name__ == "__main__":
    main()
