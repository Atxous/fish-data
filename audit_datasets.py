# label quality + train/val leakage checks over the built splits in data/final
# usage: python audit_datasets.py --checks leakage
#        python audit_datasets.py --datasets torsi_train --csv analysis_output/audit.csv

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
# same grouping the dataloader uses, so "same video" means the same thing on both ends
from fishdata.grouping import frame_key  # noqa: E402

FINAL = ROOT / "data" / "final"
DATA_CONFIG = ROOT / "configs" / "data_config.yaml"


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def audit_quality(split_dir, dim_sample):
    with open(split_dir / "annotations_coco.json") as f:
        coco = json.load(f)
    images, anns = coco.get("images", []), coco.get("annotations", [])

    # duplicate ids or filenames mean a merge went wrong somewhere upstream
    img_by_id, seen_names = {}, set()
    dup_ids = dup_names = 0
    for im in images:
        if im["id"] in img_by_id:
            dup_ids += 1
        img_by_id[im["id"]] = im
        if im["file_name"] in seen_names:
            dup_names += 1
        seen_names.add(im["file_name"])

    boxes_by_img = defaultdict(list)
    orphan = degenerate = out_of_bounds = 0
    for a in anns:
        if a["image_id"] not in img_by_id:
            orphan += 1
            continue
        bb = a.get("bbox")
        if not bb or len(bb) < 4:
            degenerate += 1
            continue
        x, y, w, h = (float(v) for v in bb[:4])
        if w <= 0 or h <= 0:
            degenerate += 1
        im = img_by_id[a["image_id"]]
        W, H = im.get("width") or 0, im.get("height") or 0
        # 1px of slack, plenty of converters round the edges out
        if W and H and (x < -1 or y < -1 or x + w > W + 1 or y + h > H + 1):
            out_of_bounds += 1
        boxes_by_img[a["image_id"]].append([x, y, w, h])

    # one animal boxed twice usually shows up as an exact repeat or a near miss
    exact_dup = near_dup = imgs_with_dups = 0
    for boxes in boxes_by_img.values():
        seen, ed, nd = set(), 0, 0
        for b in boxes:
            key = tuple(round(v, 2) for v in b)
            if key in seen:
                ed += 1
            seen.add(key)
        if len(boxes) <= 60:  # pairwise scan is O(n^2) so skip the big schools
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if iou(boxes[i], boxes[j]) > 0.9:
                        nd += 1
        exact_dup += ed
        near_dup += nd
        imgs_with_dups += bool(ed or nd)

    # what the json claims vs what the file on disk actually is, on a sample of
    # images bc opening every one of them takes forever
    imdir = split_dir / "JPEGImages"
    dim_mismatch = missing_files = checked = 0
    for im in images[:dim_sample]:
        p = imdir / im["file_name"]
        if not p.exists():
            missing_files += 1
            continue
        checked += 1
        try:
            with Image.open(p) as handle:
                if handle.size != (im.get("width"), im.get("height")):
                    dim_mismatch += 1
        except Exception:
            missing_files += 1

    empty = sum(1 for i in img_by_id if i not in boxes_by_img)
    return {
        "images": len(images),
        "annotations": len(anns),
        "empty_images": empty,
        "pct_empty": round(100 * empty / max(len(images), 1), 1),
        "exact_dup_boxes": exact_dup,
        "near_dup_pairs": near_dup,
        "images_with_dups": imgs_with_dups,
        "out_of_bounds": out_of_bounds,
        "degenerate": degenerate,
        "orphan_anns": orphan,
        "dup_image_ids": dup_ids,
        "dup_file_names": dup_names,
        "dim_checked": checked,
        "dim_mismatch": dim_mismatch,
        "missing_files": missing_files,
    }


def _groups(split_dir, pattern):
    # {video: [order, ...]} for one split
    with open(split_dir / "annotations_coco.json") as f:
        coco = json.load(f)
    frames = defaultdict(list)
    for im in coco["images"]:
        stem = Path(im["file_name"]).stem
        try:
            video, order = frame_key(stem, pattern)
        except Exception: # no pattern match, treat the file as its own video
            video, order = stem, ()
        frames[video].append(order)
    return frames


# how many val frames sit right next to a train frame in time. splitting a
# continuous recording image by image interleaves the two sides and val ends up a
# near copy of stuff we trained on. split by video/day/deployment and this stays
# near zero, only the frames at the boundary touch. needs sortable orders to mean
# anything, so datasets with no frame numbers just report nothing here
def _adjacency(train, val):
    touching = total = 0
    for video, val_orders in val.items():
        train_orders = set(train.get(video, []))
        if not train_orders:
            continue
        for order in val_orders:
            if not order:
                continue
            total += 1
            head, tail = order[:-1], order[-1] # last component is the frame number
            if (head + (tail - 1,)) in train_orders or (head + (tail + 1,)) in train_orders:
                touching += 1
    return touching, total


# does the same video show up on both sides of the split
def audit_leakage(name, spec):
    train_dir, val_dir = FINAL / f"{name}_train", FINAL / f"{name}_val"
    if not (train_dir / "annotations_coco.json").exists():
        return None
    if not (val_dir / "annotations_coco.json").exists():
        return None

    pattern = spec.get("frame_pattern")
    modality = spec.get("modality", "image")
    train, val = _groups(train_dir, pattern), _groups(val_dir, pattern)
    shared = set(train) & set(val)
    shared_frames = sum(len(train[g]) for g in shared) + sum(len(val[g]) for g in shared)
    total = sum(len(v) for v in train.values()) + sum(len(v) for v in val.values())
    pct = 100 * shared_frames / max(total, 1)

    touching, checked = _adjacency(train, val)
    adjacent = 100 * touching / checked if checked else 0.0

    if not shared:
        verdict = "clean"
    elif checked and adjacent >= 50:
        # this one holds no matter how the filenames group. val frames sitting
        # directly in between train frames is the same footage on both sides
        verdict = f"LEAKAGE ({adjacent:.0f}% of val frames adjacent to a train frame)"
    # filenames with no video or frame structure in them all collapse into a single
    # group, which then reads as "1 group shared". that is the grouping giving up,
    # not real leakage, so call it what it is
    elif len(train) <= 1 and sum(len(v) for v in train.values()) > 100 and not checked:
        verdict = "no frame structure - cannot assess"
    elif modality == "video":
        verdict = f"LEAKAGE ({pct:.1f}% of frames in shared videos)"
    else:
        verdict = f"shared groups ({pct:.1f}% of frames)"

    return {
        "dataset": name,
        "modality": modality,
        "train_groups": len(train),
        "val_groups": len(val),
        "shared_groups": len(shared),
        "shared_frames": shared_frames,
        "val_adjacent_pct": f"{adjacent:.0f}" if checked else "-",
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="final split dir names like torsi_train, default is all of them")
    ap.add_argument("--checks", nargs="*", default=["quality", "leakage"],
                    choices=["quality", "leakage"])
    ap.add_argument("--dim-sample", type=int, default=300,
                    help="how many images per split to actually open for the width/height check")
    ap.add_argument("--csv", default=None, help="dump the quality table here too")
    args = ap.parse_args()

    if not FINAL.exists():
        print(f"no {FINAL}, process the datasets first")
        return

    if "quality" in args.checks:
        splits = args.datasets or sorted(
            d.name for d in FINAL.iterdir()
            if d.is_dir() and (d / "annotations_coco.json").exists()
        )
        rows = []
        for name in splits:
            split_dir = FINAL / name
            if not (split_dir / "annotations_coco.json").exists():
                print(f"[skip] {name}: no annotations_coco.json")
                continue
            row = {"split": name, **audit_quality(split_dir, args.dim_sample)}
            rows.append(row)

        # pad every column to its widest value so the table lines up in a terminal
        cols = list(rows[0].keys()) if rows else []
        widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
        print("  ".join(c.ljust(widths[c]) for c in cols))
        for r in rows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

        if args.csv:
            out = Path(args.csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nwrote {out}")

    if "leakage" in args.checks:
        config = yaml.safe_load(open(DATA_CONFIG))
        print("\n=== train/val leakage ===")
        rows = []
        for name, spec in sorted(config["datasets"].items()):
            row = audit_leakage(name, spec or {})
            if row is None:
                print(f"[skip] {name}: missing final train/val dirs")
                continue
            rows.append(row)
        cols = ["dataset", "modality", "train_groups", "val_groups",
                "shared_groups", "shared_frames", "val_adjacent_pct", "verdict"]
        widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
        print("  ".join(c.ljust(widths[c]) for c in cols))
        for r in rows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


if __name__ == "__main__":
    main()
