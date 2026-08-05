# draws the GT boxes over sample images and dumps a contact sheet per split
# usage: python render_overlays.py --datasets noaa_puget_train torsi_train --n 12
#        python render_overlays.py --all --n 9 --out gt_overlays_v2

import argparse
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # no display on the cluster
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw

# read straight out of data/final, where JPEGImages and the json name the exact same
# files bc everything got prefixed at processing time. the inspect_* scripts go
# looking in data/raw by basename instead and can happily pair a box with the wrong frame
FINAL_DIR = Path(__file__).resolve().parent / "data" / "final"


def load_coco(ds_dir: Path):
    with open(ds_dir / "annotations_coco.json") as f:
        coco = json.load(f)
    img_by_id = {im["id"]: im for im in coco["images"]}
    boxes_by_img = {}
    for a in coco.get("annotations", []):
        bb = a.get("bbox")
        if not bb or len(bb) < 4:
            continue
        boxes_by_img.setdefault(a["image_id"], []).append([float(v) for v in bb[:4]])
    return coco, img_by_id, boxes_by_img


def pick_ids(img_by_id, boxes_by_img, mode, n, rng):
    annotated = [i for i in boxes_by_img if i in img_by_id]
    empty = [i for i in img_by_id if i not in boxes_by_img]
    if mode == "annotated":
        pool = annotated[:]
        rng.shuffle(pool)
    elif mode == "empty":
        pool = empty[:]
        rng.shuffle(pool)
    elif mode == "crowded":
        pool = sorted(annotated, key=lambda i: -len(boxes_by_img[i])) # busiest first
    elif mode == "mixed":
        a, e = annotated[:], empty[:]
        rng.shuffle(a)
        rng.shuffle(e)
        k = max(1, n // 3) # about a third empty frames
        pool = e[:k] + a[: n - k]
        rng.shuffle(pool)
    else:
        raise ValueError(mode)
    return pool[:n]


# contact sheet, one image per cell with its boxes drawn on
def draw_grid(ds_name, ds_dir, img_by_id, boxes_by_img, ids, out_path, cols=None):
    if not ids:
        print(f"  [{ds_name}] nothing to draw in this mode")
        return False
    cols = cols or min(4, len(ids))
    rows = math.ceil(len(ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize = (5.2 * cols, 4.0 * rows))
    axes = [axes] if rows * cols == 1 else list(axes.flat) # subplots gives a bare axis for a 1x1

    for ax in axes:
        ax.axis("off")

    for ax, img_id in zip(axes, ids):
        im = img_by_id[img_id]
        p = ds_dir / "JPEGImages" / im["file_name"]
        try:
            pic = Image.open(p).convert("RGB")
        except Exception as e:
            ax.set_title(f"CANNOT OPEN\n{im['file_name'][:40]}\n{e}", fontsize=6)
            continue
        ax.imshow(pic)
        boxes = boxes_by_img.get(img_id, [])
        for (x, y, w, h) in boxes:
            ax.add_patch(patches.Rectangle(
                (x, y), w, h, linewidth=1.4, edgecolor="lime", facecolor="none"))
        # call it out in the title when the json size and the real file disagree,
        # that means the boxes are in a different coordinate space than the pixels
        W, H = pic.size
        cw, ch = im.get("width"), im.get("height")
        flag = "" if (cw, ch) == (W, H) else f"  !DIM coco={cw}x{ch} real={W}x{H}"
        ax.set_title(f"{im['file_name'][:46]}\n{len(boxes)} boxes  {W}x{H}{flag}",
                     fontsize=7)

    fig.suptitle(f"{ds_name}  —  GT overlays (green = annotation bbox)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{ds_name}] wrote {out_path} ({len(ids)} images)")
    return True


# full res one per file, drawn with PIL so matplotlib isn't resampling the image
# under us and hiding the tiny boxes
def draw_singles(ds_name, ds_dir, img_by_id, boxes_by_img, ids, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, img_id in enumerate(ids):
        im = img_by_id[img_id]
        p = ds_dir / "JPEGImages" / im["file_name"]
        try:
            pic = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"    cannot open {p}: {e}")
            continue
        d = ImageDraw.Draw(pic)
        lw = max(2, int(min(pic.size) / 300)) # thicker lines on the bigger images
        for (x, y, w, h) in boxes_by_img.get(img_id, []):
            d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=lw)
        pic.save(out_dir / f"{prefix}_{idx:02d}_{Path(im['file_name']).stem[:60]}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="final split dir names like noaa_puget_train")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--mode", default="annotated",
                    choices=["annotated", "empty", "crowded", "mixed"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="gt_overlays")
    ap.add_argument("--singles", action="store_true",
                    help="also write out the full res pngs one per image")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.all:
        targets = sorted(d.name for d in FINAL_DIR.iterdir() if d.is_dir())
    else:
        targets = args.datasets or []
    if not targets:
        print("nothing to do, pass --datasets or --all")
        return

    out_root = Path(args.out)
    for name in targets:
        ds_dir = FINAL_DIR / name
        if not (ds_dir / "annotations_coco.json").exists():
            print(f"[skip] {name}: no annotations_coco.json")
            continue
        _, img_by_id, boxes_by_img = load_coco(ds_dir)
        ids = pick_ids(img_by_id, boxes_by_img, args.mode, args.n, rng)
        draw_grid(name, ds_dir, img_by_id, boxes_by_img, ids,
                  out_root / f"{name}__{args.mode}.png")
        if args.singles:
            draw_singles(name, ds_dir, img_by_id, boxes_by_img, ids,
                         out_root / name, args.mode)


if __name__ == "__main__":
    main()
