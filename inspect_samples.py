import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

PROCESSING_DIR = Path("./data/processing")
OUT_ROOT = Path("./inspection")

CANDIDATE_FILENAMES = [
    "annotations_coco_compressed.json",
    "compressed_annotations.json",
    "annotations_coco_1_indexed.json",
    "annotations_coco.json",
]


def find_coco_file(dataset_dir: Path):
    for name in CANDIDATE_FILENAMES:
        p = dataset_dir / name
        if p.exists():
            return p
    for pattern in ("*compressed*.json", "*coco*.json", "*.json"):
        matches = sorted(dataset_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def find_image_path(dataset_dir: Path, file_name: str):
    dataset_name = dataset_dir.name
    raw_dir = Path("data/raw") / dataset_name

    # candidate filenames
    base = Path(file_name).name
    prefixed = f"{dataset_name}_{base}"
    stripped = base
    if base.startswith(f"{dataset_name}_"):
        stripped = base[len(dataset_name) + 1:]
    candidates = [file_name, base, prefixed, stripped]

    search_dirs = [
        dataset_dir / "JPEGImages",
        dataset_dir / "images",
        dataset_dir,
        raw_dir / "JPEGImages",
        raw_dir / "images",
        raw_dir,
    ]
    for d in search_dirs:
        for fn in candidates:
            p = d / fn
            if p.exists():
                return p

    for root in (dataset_dir, raw_dir):
        if root.exists():
            matches = list(root.rglob(base))
            if matches:
                return matches[0]
    return None


def draw(image_path: Path, boxes, out_path: Path, title: str):
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"    cannot open {image_path}: {e}")
        return False

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(img)
    for (x, y, w, h) in boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.5,
                                       edgecolor="lime", facecolor="none"))
    ax.set_title(f"{title}  ({len(boxes)} boxes)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


def process_dataset(name: str, dataset_dir: Path, n: int, n_empty: int, rng):
    coco_path = find_coco_file(dataset_dir)
    if coco_path is None:
        print(f"[skip] {name}: no COCO json")
        return

    with open(coco_path) as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    if not images:
        print(f"[skip] {name}: no images in {coco_path.name}")
        return

    # group boxes by image_id
    boxes_by_img = {}
    for a in annotations:
        bbox = a.get("bbox")
        if bbox and len(bbox) >= 4:
            boxes_by_img.setdefault(a["image_id"], []).append(bbox[:4])

    img_by_id = {img["id"]: img for img in images}
    annotated_ids = [i for i in boxes_by_img if i in img_by_id]
    empty_ids = [img["id"] for img in images if img["id"] not in boxes_by_img]

    rng.shuffle(annotated_ids)
    rng.shuffle(empty_ids)
    pick_annotated = annotated_ids[:n]
    pick_empty = empty_ids[:n_empty]

    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{name}] {len(annotated_ids)} annotated imgs, {len(empty_ids)} empty; "
          f"adding {len(pick_annotated)} annotated + {len(pick_empty)} empty")

    saved = 0
    for idx, img_id in enumerate(pick_annotated):
        img = img_by_id[img_id]
        ip = find_image_path(dataset_dir, img["file_name"])
        if ip is None:
            print(f"missing image file: {img['file_name']}")
            continue
        out = out_dir / f"annotated_{idx:02d}_{Path(img['file_name']).stem}.png"
        if draw(ip, boxes_by_img[img_id], out, name):
            saved += 1

    for idx, img_id in enumerate(pick_empty):
        img = img_by_id[img_id]
        ip = find_image_path(dataset_dir, img["file_name"])
        if ip is None:
            print(f"missing image file: {img['file_name']}")
            continue
        out = out_dir / f"EMPTY_{idx:02d}_{Path(img['file_name']).stem}.png"
        draw(ip, [], out, f"{name} [labeled empty]")

    print(f"saved {saved} annotated samples to {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15,
                    help="images to add per dataset, default 15")
    ap.add_argument("--n-empty", type=int, default=3,
                    help="zero-box images to add, default 3")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not PROCESSING_DIR.exists():
        print(f"No {PROCESSING_DIR}. Process datasets first.")
        return

    rng = random.Random(args.seed)
    dataset_dirs = sorted(d for d in PROCESSING_DIR.iterdir() if d.is_dir())
    if not dataset_dirs:
        print(f"{PROCESSING_DIR} is empty.")
        return

    for d in dataset_dirs:
        process_dataset(d.name, d, args.n, args.n_empty, rng)

    print("Done")


if __name__ == "__main__":
    main()
