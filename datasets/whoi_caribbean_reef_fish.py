"""
WHOI Reef Solutions — Caribbean Coral Reef Fish Dataset
Paper: Cai et al., ICCV 2025 Workshops (CV4E).
Data:  Google Drive zip (file id below).

Extracted layout (corefish_data...):
  images/images/<survey>/<clip>/<frame>.jpg   # frames nested 3 deep; frame
                                              # basenames REPEAT across clips
  labels_fishonly/ , labels_species/
  coco_fishonly.json     <- single 'fish' category (what we use)
  coco_species.json      <- species labels (ignored for CFD)
  {train,val,test}_fishonly_split.txt   <- official by-year splits
  yolo_*_dataset.yaml

We use coco_fishonly.json directly (no YOLO parsing), resolve each image by its
RELATIVE PATH (basename matching fails because frame names repeat per clip),
copy frames into JPEGImages under a flattened '<survey>__<clip>__<frame>' name,
and honor the official train split (val+test -> our val).

Categories: single 'fish'.
"""

import os
import json
import shutil
import random
from pathlib import Path

from PIL import Image

from datasets.settings import Settings
from datasets.utils import (
    extract_downloaded_file,
    compress_annotations_to_single_category,
    convert_coco_annotations_from_0_indexed_to_1_indexed,
    split_coco_dataset_into_train_validation,
    add_dataset_shortname_prefix_to_image_names,
    save_preview_image,
    CompressionType,
)

DATASET_SHORTNAME = "whoi_caribbean_reef_fish"
CATEGORIES_FILTER = None  # every box is a fish

GDRIVE_FILE_ID = "1LENr6D8XW8ivusF2riS0v27Grwa1Uj2q"
ARCHIVE_NAME = "whoi_caribbean_reef_fish.zip"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

COCO_FISHONLY = "coco_fishonly.json"
TRAIN_SPLIT_FILE = "train_fishonly_split.txt"

# their train/val/test -> our train/val. test folds into val by default; set
# "test" to None to exclude it from the CFD splits entirely.
SOURCE_SPLIT_MAP = {"train": "train", "val": "val", "test": "val"}

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
coco_annotations_1_indexed = processing_dir / "whoi_caribbean_reef_fish_1_indexed.json"
compressed_annotations_path = processing_dir / "annotations_coco_compressed.json"


# ---------------------------------------------------------------------------
# locate the extracted dataset
# ---------------------------------------------------------------------------

def _find_base_dir(raw_path: Path) -> Path:
    coco = next(raw_path.rglob(COCO_FISHONLY), None)
    if coco is None:
        raise FileNotFoundError(f"{COCO_FISHONLY} not found under {raw_path}")
    return coco.parent


def _images_root(base_dir: Path) -> Path:
    for cand in (base_dir / "images" / "images", base_dir / "images", base_dir):
        if cand.is_dir():
            # prefer a dir that actually contains images somewhere below it
            if any(p.suffix.lower() in IMAGE_EXTS for p in cand.rglob("*")):
                return cand
    return base_dir


def _has_extracted_data(path: Path) -> bool:
    return path.exists() and any(p.suffix.lower() in IMAGE_EXTS for p in path.rglob("*"))


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if _has_extracted_data(download_path):
        print("Extracted data already present in raw/, skipping download.")
        return
    archive_path = download_path / ARCHIVE_NAME
    if not archive_path.exists():
        try:
            import gdown
        except ImportError as e:
            raise ImportError("pip install gdown to fetch the Google Drive zip.") from e
        print("Downloading from Google Drive ...")
        gdown.download(id=GDRIVE_FILE_ID, output=str(archive_path), quiet=False)
    print("Extracting ...")
    extract_downloaded_file(archive_path, download_path, CompressionType.ZIP)


# ---------------------------------------------------------------------------
# resolve images by relative path (NOT basename: frame names repeat per clip)
# ---------------------------------------------------------------------------

def _build_relpath_index(images_root: Path):
    """Map the last-3-path-components key (survey/clip/frame) -> Path, plus a
    full relpath map. Lets us resolve COCO file_names regardless of how many
    leading dirs they include."""
    by_suffix3, by_relpath = {}, {}
    for p in images_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = p.relative_to(images_root).as_posix().lower()
            by_relpath[rel] = p
            by_suffix3["/".join(rel.split("/")[-3:])] = p
    return by_relpath, by_suffix3


def _resolve_image(file_name, images_root, by_relpath, by_suffix3):
    fn = file_name.replace("\\", "/").lstrip("./")
    direct = images_root / fn
    if direct.exists():
        return direct
    parts = fn.split("/")
    for i in range(len(parts)):  # strip leading dirs (images/, images/images/, ...)
        cand = images_root / "/".join(parts[i:])
        if cand.exists():
            return cand
    low = fn.lower()
    if low in by_relpath:
        return by_relpath[low]
    return by_suffix3.get("/".join(low.split("/")[-3:]))


def convert_to_coco(raw_path: Path):
    if coco_annotations_path.exists():
        print(f"COCO dataset already exists: {coco_annotations_path}")
        return

    base_dir = _find_base_dir(raw_path)
    images_root = _images_root(base_dir)
    print(f"base: {base_dir}\nimages_root: {images_root}")

    with open(base_dir / COCO_FISHONLY) as f:
        src = json.load(f)
    by_relpath, by_suffix3 = _build_relpath_index(images_root)

    coco_images_path.mkdir(parents=True, exist_ok=True)
    anns_by_img = {}
    for a in src.get("annotations", []):
        bbox = a.get("bbox")
        if bbox and len(bbox) >= 4:
            anns_by_img.setdefault(a["image_id"], []).append(bbox[:4])

    images, annotations = [], []
    new_id, ann_id, missing = 0, 0, 0
    for im in src.get("images", []):
        disk = _resolve_image(im["file_name"], images_root, by_relpath, by_suffix3)
        if disk is None:
            missing += 1
            continue
        rel = disk.relative_to(images_root).as_posix()
        flat = rel.replace("/", "__")  # encodes survey/clip/frame, unique
        dst = coco_images_path / flat
        if not dst.exists():
            shutil.copy2(disk, dst)
        W = im.get("width"); H = im.get("height")
        if not W or not H:
            with Image.open(dst) as pim:
                W, H = pim.size
        images.append({"id": new_id, "file_name": flat, "width": W, "height": H})
        for (x, y, w, h) in anns_by_img.get(im["id"], []):
            annotations.append({"id": ann_id, "image_id": new_id, "category_id": 0,
                                "bbox": [x, y, w, h], "area": float(w) * float(h),
                                "iscrowd": 0})
            ann_id += 1
        new_id += 1

    if not images:
        raise RuntimeError("Resolved 0 images from coco_fishonly.json on disk.")
    if missing:
        print(f"[warn] {missing} COCO images could not be located on disk")

    with open(coco_annotations_path, "w") as f:
        json.dump({"images": images, "annotations": annotations,
                   "categories": [{"id": 0, "name": "fish"}]}, f)
    print(f"{len(images)} images, {len(annotations)} boxes -> {coco_annotations_path}")


# ---------------------------------------------------------------------------
# split: honor the official train_fishonly_split.txt (val+test -> our val)
# ---------------------------------------------------------------------------

def _normalize(s: str):
    s = s.strip().replace("\\", "/").lstrip("./").lower()
    while s.startswith("images/"):
        s = s[len("images/"):]
    base = os.path.splitext(s)[0]
    # No basename-only variant: frame basenames (e.g. "frame_000") repeat
    # identically across every clip in every split, so a basename-only match
    # would make every image match every other clip's split membership.
    return {s, base, s.replace("/", "__"), base.replace("/", "__")}


def _load_train_ids(base_dir: Path):
    p = base_dir / TRAIN_SPLIT_FILE
    if not p.exists():
        return None
    ids = set()
    for line in p.read_text().splitlines():
        s = line.split(",")[0].strip()
        if s:
            ids |= _normalize(s)
    return ids


def get_train_images(image_folder: Path) -> list[str]:
    base_dir = _find_base_dir(settings.raw_dir / DATASET_SHORTNAME)
    train_ids = _load_train_ids(base_dir)
    prefix = f"{DATASET_SHORTNAME}_"
    all_images = [p.name for p in image_folder.glob("*") if p.suffix.lower() in IMAGE_EXTS]

    if train_ids:
        train = []
        for name in all_images:
            flat = name[len(prefix):] if name.startswith(prefix) else name
            rel = flat.replace("__", "/")
            if _normalize(rel) & train_ids:
                train.append(name)
        if train:
            print(f"Official split: {len(train)}/{len(all_images)} images -> train")
            return train
        print("[warn] official split matched 0 images; falling back to by-clip split")

    # fallback: random split by clip (all frames of a clip stay together)
    clips = {}
    for name in all_images:
        flat = name[len(prefix):] if name.startswith(prefix) else name
        clip = "__".join(flat.split("__")[:-1]) or flat
        clips.setdefault(clip, []).append(name)
    keys = sorted(clips)
    random.seed(settings.random_state)
    random.shuffle(keys)
    n_train = max(1, int(round(len(keys) * (1 - settings.train_val_split_ratio))))
    train_keys = set(keys[:n_train])
    return [n for k in train_keys for n in clips[k]]


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_to_coco(raw_download_path)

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

    train_image_names = get_train_images(coco_images_path)
    predicate = lambda image_name: image_name in set(train_image_names)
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
        predicate,
    )


if __name__ == "__main__":
    main()
