# box stats + histograms for everything sitting in data/processing
# usage: python analyze.py   (writes analysis_output/summary.csv and the pngs)

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # no display on the cluster
import matplotlib.pyplot as plt

PROCESSING_DIR = Path("./data/processing")
OUT_DIR = Path("./analysis_output")
OUT_DIR.mkdir(exist_ok=True)

# in preference order, the most processed json first
CANDIDATE_FILENAMES = [
    "annotations_coco_compressed.json",
    "annotations_coco_1_indexed.json",
    "annotations_coco.json",
]


def find_coco_file(dataset_dir: Path):
    for name in CANDIDATE_FILENAMES:
        p = dataset_dir / name
        if p.exists():
            return p

    # nothing we know by name, so go fishing
    for pattern in ("*compressed*.json", "*coco*.json"):
        matches = sorted(dataset_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def analyze_dataset(name: str, coco_path: Path):
    with open(coco_path) as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    if not images:
        return {"dataset": name, "coco_file": coco_path.name,
                "status": "no images key", "num_images": 0,
                "total_annotations": len(annotations),
                "median_boxes_per_image": "", "median_box_area_pct": ""}

    # some of these ship segmentation or track ids only, nothing to measure there
    has_bbox = any("bbox" in a and a["bbox"] for a in annotations)
    if not has_bbox:
        return {"dataset": name, "coco_file": coco_path.name,
                "status": "no bbox annotations (segmentation/tracking?)",
                "num_images": len(images),
                "total_annotations": len(annotations),
                "median_boxes_per_image": "", "median_box_area_pct": ""}

    # how many fish per image (images with zero boxes count as 0)
    counts_by_image_id = Counter(a["image_id"] for a in annotations)
    boxes_per_image = [counts_by_image_id.get(img["id"], 0) for img in images]

    plt.figure(figsize = (8, 5))
    max_b = max(boxes_per_image) if boxes_per_image else 0
    bins = range(0, max(max_b + 2, 2))
    plt.hist(boxes_per_image, bins=bins, align="left", edgecolor="black")
    plt.xlabel("Boxes per image")
    plt.ylabel("Number of images")
    plt.title(f"{name}: boxes per image (n={len(images)} images)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{name}_boxes_per_image.png", dpi=120)
    plt.close()

    # box area relative to the image, which is the number that actually tells us
    # how tiny the fish are once everything is resized to the same input size
    img_dims = {img["id"]: (img.get("width"), img.get("height")) for img in images}
    ratios = []
    missing_dims = 0
    for a in annotations:
        bbox = a.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        w, h = img_dims.get(a["image_id"], (None, None))
        if not w or not h: # a few datasets leave width/height null
            missing_dims += 1
            continue
        box_area = bbox[2] * bbox[3]
        img_area = w * h
        if img_area > 0:
            ratios.append(100.0 * box_area / img_area)

    if ratios:
        plt.figure(figsize = (8, 5))
        plt.hist(ratios, bins=50, edgecolor="black")
        plt.xlabel("Box area as % of image area")
        plt.ylabel("Number of boxes")
        plt.title(f"{name}: annotation size (n={len(ratios)} boxes)")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{name}_box_size.png", dpi=120)
        plt.close()

    # median rather than mean, a handful of crowded frames drags the mean way up
    def median(xs):
        if not xs:
            return ""
        s = sorted(xs)
        n = len(s)
        mid = n // 2
        return round((s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2), 3)

    status = "ok"
    if missing_dims:
        status = f"ok ({missing_dims} boxes skipped: missing image w/h)"

    return {
        "dataset": name,
        "coco_file": coco_path.name,
        "status": status,
        "num_images": len(images),
        "total_annotations": len(annotations),
        "median_boxes_per_image": median(boxes_per_image),
        "median_box_area_pct": median(ratios),
    }


def main():
    FINAL_DIR = Path("./data/final")
    dataset_dirs = sorted(d for d in PROCESSING_DIR.iterdir() if d.is_dir())

    # if FINAL_DIR.exists():
    #     dataset_dirs += sorted(d for d in FINAL_DIR.iterdir()
    #                         if d.is_dir() and (d / "annotations_coco.json").exists())

    rows = []
    for d in dataset_dirs:
        coco_path = find_coco_file(d)
        if coco_path is None:
            print(f"[skip] {d.name}: no COCO json found")
            rows.append({"dataset": d.name, "coco_file": "", "status": "no COCO file",
                         "num_images": "", "total_annotations": "",
                         "median_boxes_per_image": "", "median_box_area_pct": ""})
            continue
        print(f"[analyze] {d.name}  ({coco_path.name})")
        try:
            rows.append(analyze_dataset(d.name, coco_path))
        except Exception as e:
            print(f"[error] {d.name}: {e}")
            rows.append({"dataset": d.name, "coco_file": coco_path.name,
                         "status": f"error: {e}", "num_images": "",
                         "total_annotations": "", "median_boxes_per_image": "",
                         "median_box_area_pct": ""})

    # one row per dataset, easiest thing to eyeball side by side
    csv_path = OUT_DIR / "summary.csv"
    fields = ["dataset", "coco_file", "status", "num_images", "total_annotations",
              "median_boxes_per_image", "median_box_area_pct"]

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("Done")


if __name__ == "__main__":
    main()
