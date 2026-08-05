"""
Salmon Computer Vision Dataset
Source: https://github.com/Salmon-Computer-Vision/salmon-computer-vision
Export: export_yolov6_combined_bear_kitwanga_preprocess_yolo

YOLO labels under labels/{train,valid,test}, frames under images/{train,valid,test};
no data.yaml. Class names are read from the shipped COCO instances files (only
valid+test ship COCO, so we convert ALL splits from the YOLO labels to keep
train). Conversion is direct (not supervision.from_yolo/as_coco, which copied
images but failed to write the annotations json).

Categories kept: All (compressed to single 'fish').
Split: by source video so frames from one clip don't straddle train/val.
"""

import os
import json
import shutil
import random
from pathlib import Path

from PIL import Image

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    compress_annotations_to_single_category,
    convert_coco_annotations_from_0_indexed_to_1_indexed,
    split_coco_dataset_into_train_validation,
    add_dataset_shortname_prefix_to_image_names,
    save_preview_image,
    CompressionType,
)

DATASET_SHORTNAME = "salmon_computer_vision"
CATEGORIES_FILTER = None  # all categories are fish (pacific salmon species)

SALMON_ARCHIVE_URL = "https://www.dropbox.com/scl/fo/rr8ht49arklvda1l6suuf/AKUVdaJv77b3gC9YpPvJSLE/yolov6_salmon.tar.gz?rlkey=u3yqhlpwkbxqtdhqwounb2cds&dl=1"

IMAGES_SUBDIR = "images"
LABELS_SUBDIR = "labels"
ANNOTATIONS_SUBDIR = "annotations"
ARCHIVE_NAME = "yolov6_salmon.tar.gz"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
coco_annotations_1_indexed = processing_dir / "salmon_1_indexed_annotations.json"
compressed_annotations_path = processing_dir / "annotations_coco_compressed.json"


def _resolve_yolo_dirs(raw_path: Path):
    candidates = [raw_path] + [p for p in raw_path.iterdir() if p.is_dir()]
    for base in candidates:
        if (base / IMAGES_SUBDIR).exists() and (base / LABELS_SUBDIR).exists():
            return base / IMAGES_SUBDIR, base / LABELS_SUBDIR, base
    raise FileNotFoundError(
        f"Could not locate {IMAGES_SUBDIR}/ and {LABELS_SUBDIR}/ under {raw_path}."
    )


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    try:
        _resolve_yolo_dirs(download_path)
        print("Extracted YOLO dataset already present in raw/, skipping download.")
        return
    except FileNotFoundError:
        pass
    if SALMON_ARCHIVE_URL is None:
        raise NotImplementedError(f"Place the extracted dataset in {download_path}.")
    archive_path = download_path / ARCHIVE_NAME
    if not archive_path.exists():
        print("Downloading Salmon Computer Vision archive (large)...")
        download_file(SALMON_ARCHIVE_URL, archive_path)
    print("Extracting...")
    extract_downloaded_file(archive_path, download_path, CompressionType.TAR)


def _class_names_from_coco(base_dir: Path):
    ann_dir = base_dir / ANNOTATIONS_SUBDIR
    for fname in ("instances_valid.json", "instances_test.json", "instances_train.json"):
        p = ann_dir / fname
        if not p.exists():
            continue
        with open(p) as f:
            coco = json.load(f)
        cats = sorted(coco.get("categories", []), key=lambda c: c["id"])
        names = [c["name"] for c in cats]
        if names:
            return names
    return None


# ---------------------------------------------------------------------------
# direct YOLO -> COCO (recursive over images/<split>; no supervision dependency)
# ---------------------------------------------------------------------------

def _iter_images(root: Path):
    # os.walk uses scandir and already separates files from dirs, so this
    # avoids materializing + sorting ~1.4M Path objects and a per-path
    # is_file() stat (which stalled on NFS). Intra-directory order does not
    # matter for correctness: frame basenames are unique across splits, so the
    # dedup rename never fires and the split groups by video regardless.
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                yield Path(dirpath) / fn


def _build_label_index(labels_root: Path) -> dict:
    """Index every label file by stem ONCE.

    The previous implementation fell back to `labels_root.rglob(stem + '.txt')`
    for every image whose relative path didn't line up, which is a full
    recursive walk per image -> O(N^2) over ~920k frames (the reason this
    dataset never finished). Building the index a single time makes lookups O(1).
    """
    index = {}
    for i, p in enumerate(labels_root.rglob("*.txt")):
        index.setdefault(p.stem, p)
        if i % 200000 == 0:
            print(f"  indexing labels... {i}", flush=True)
    return index


def _label_for(img: Path, images_root: Path, labels_root: Path, label_index: dict):
    rel = img.relative_to(images_root).with_suffix(".txt")
    cand = labels_root / rel
    if cand.exists():
        return cand
    return label_index.get(img.stem)


def _yolo_nums_to_bbox(nums, W, H):
    if len(nums) == 4:
        cx, cy, bw, bh = nums
        return (cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H
    if len(nums) >= 6 and len(nums) % 2 == 0:
        xs = [nums[i] * W for i in range(0, len(nums), 2)]
        ys = [nums[i] * H for i in range(1, len(nums), 2)]
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    return None


def _parse_label(lbl: Path):
    """Return the list of (class_id, [nums]) rows in a YOLO label file, or []."""
    if lbl is None:
        return []
    rows = []
    for line in lbl.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        rows.append((int(float(parts[0])), [float(v) for v in parts[1:]]))
    return rows


def yolo_dir_to_coco(images_root, labels_root, class_names, images_out, coco_out,
                     positives_only=False):
    """Convert a YOLO split tree to COCO.

    Empty (fish-free) frames are kept by default, consistent with the rest of
    this pipeline — most video datasets here retain their background frames
    (brackish ~62%, noaa_puget ~70%, mit_river_herring ~78% empty), which act
    as negatives for the detector. Set positives_only=True to drop frames with
    no box (the salmon export is ~1.39M frames, ~69% empty).
    """
    images_out.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    img_id = ann_id = 0
    n_scanned = 0
    used = set()
    dims_cache = {}

    label_index = _build_label_index(labels_root)
    print(f"Indexed {len(label_index)} label files")

    for img in _iter_images(images_root):
        n_scanned += 1
        if n_scanned % 50000 == 0:
            print(f"  scanned {n_scanned} images, kept {len(images)} "
                  f"({len(annotations)} boxes)", flush=True)

        rows = _parse_label(_label_for(img, images_root, labels_root, label_index))
        if positives_only and not rows:
            continue

        base = img.name
        if base in used:
            base = f"{img.parent.name}_{base}"
        used.add(base)
        dst = images_out / base
        if not dst.exists():
            # Hardlink instead of copy: raw and processing are on the same
            # filesystem and the images are read-only, so this avoids ~92GB of
            # byte copies over NFS for the 1.39M frames (uses inodes, ~0 bytes).
            # The later prefix-rename only moves the processing dir entry, so
            # the raw source is left intact. Fall back to a real copy if the
            # source/dest happen to be on different filesystems.
            try:
                os.link(img, dst)
            except OSError:
                shutil.copy2(img, dst)
        # Dimensions are cached per source video: every frame of one salmon
        # video shares the same resolution, so we open ~one image per video
        # instead of all 1.39M (each PIL open is an NFS header read).
        vid_key = "_".join(img.stem.split("_")[:-1]) or img.stem
        wh = dims_cache.get(vid_key)
        if wh is None:
            try:
                with Image.open(dst) as im:
                    wh = im.size
            except Exception as e:
                print(f"  skipping unreadable image {base}: {e}")
                continue
            dims_cache[vid_key] = wh
        W, H = wh
        images.append({"id": img_id, "file_name": base, "width": W, "height": H})

        for cls, nums in rows:
            box = _yolo_nums_to_bbox(nums, W, H)
            if box is None:
                continue
            x, y, w, h = box
            x = max(0.0, min(x, W)); y = max(0.0, min(y, H))
            w = max(0.0, min(w, W - x)); h = max(0.0, min(h, H - y))
            if w <= 0 or h <= 0:
                continue
            annotations.append({"id": ann_id, "image_id": img_id,
                                "category_id": cls, "bbox": [x, y, w, h],
                                "area": w * h, "iscrowd": 0})
            ann_id += 1
        img_id += 1

    print(f"Scanned {n_scanned} images, kept {len(images)} with fish "
          f"({len(annotations)} boxes)")
    if not images:
        raise RuntimeError(f"No images found under {images_root} (recursive search).")

    max_cls = max((a["category_id"] for a in annotations), default=-1)
    names = list(class_names or [])
    while len(names) <= max_cls:
        names.append(f"class_{len(names)}")
    categories = [{"id": i, "name": n} for i, n in enumerate(names)]

    with open(coco_out, "w") as f:
        json.dump({"images": images, "annotations": annotations,
                   "categories": categories}, f)
    print(f"{len(images)} images, {len(annotations)} boxes -> {coco_out}")


def convert_yolo_to_coco(raw_path: Path):
    if coco_annotations_path.exists():
        print(f"COCO dataset already exists: {coco_annotations_path}")
        return
    images_dir, labels_dir, base_dir = _resolve_yolo_dirs(raw_path)
    names = _class_names_from_coco(base_dir)  # may be None -> padded to class_N
    yolo_dir_to_coco(images_dir, labels_dir, names,
                     coco_images_path, coco_annotations_path)


def get_train_images_by_video(image_folder: Path) -> set[str]:
    # Return a set: the split calls the predicate once per image, so a list
    # membership test would be O(n^2) across ~920k frames.
    all_images = list(image_folder.glob("*.jpg"))
    videos = {}
    for img in all_images:
        video_key = "_".join(img.stem.split("_")[:-1]) or img.stem
        videos.setdefault(video_key, []).append(img.name)

    video_keys = sorted(videos)
    random.seed(settings.random_state)
    random.shuffle(video_keys)
    n_train = int(len(video_keys) * (1 - settings.train_val_split_ratio))
    train_videos = set(video_keys[:n_train])
    return {name for k in train_videos for name in videos[k]}


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_yolo_to_coco(raw_download_path)

    convert_coco_annotations_from_0_indexed_to_1_indexed(
        coco_annotations_path, coco_annotations_1_indexed
    )
    compress_annotations_to_single_category(
        coco_annotations_1_indexed, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=coco_images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    save_preview_image(coco_images_path, compressed_annotations_path, DATASET_SHORTNAME)

    # set(), not list: the predicate below is a membership test run once
    # per image, which is O(n^2) against a list (salmon is 1.39M images).
    train_image_names = set(get_train_images_by_video(coco_images_path))
    should_the_image_be_included_in_train_set = (
        lambda image_name: image_name in train_image_names
    )
    train_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.train_dataset_suffix}"
    )
    val_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.val_dataset_suffix}"
    )
    train_dataset_path.mkdir(parents=True, exist_ok=True)
    val_dataset_path.mkdir(parents=True, exist_ok=True)

    split_coco_dataset_into_train_validation(
        coco_images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_the_image_be_included_in_train_set,
    )


if __name__ == "__main__":
    main()
