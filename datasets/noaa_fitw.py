"""
NOAA Labeled Fishes in the Wild
Source: https://www.fisheries.noaa.gov/west-coast/science-data/labeled-fishes-wild
        (NMFS / SWFSC; v1.1, ~423 MB)
Split logic: Random
Categories kept: All (single 'fish' category)
"""

import json
import shutil
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    get_train_images_with_random_splitting,
    split_coco_dataset_into_train_validation,
    save_preview_image,
)

DATASET_SHORTNAME = "noaa_fitw"
NOAA_URL = "https://storage.googleapis.com/nmfs_odp_swfsc/Fisheries%20Resources%20Division/Labeled_Fishes_In_The_Wild.zip"
CATEGORIES_FILTER = None  # all fish

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if any(download_path.rglob("*.dat")):
        print("Data already present")
        return
    if NOAA_URL is None:
        raise NotImplementedError(
            "Set NOAA_URL to the v1.1 (~423 MB) archive link from the NOAA page, or "
            f"extract the dataset manually into {download_path}."
        )
    archive = download_path / "labeled_fishes_in_the_wild.zip"
    if not archive.exists():
        print("Downloading NOAA Labeled Fishes in the Wild...")
        download_file(NOAA_URL, archive)
    print("Extracting...")
    extract_downloaded_file(archive, download_path)


def normalize_name(name_str: str) -> str:
    """Standardizes string comparison to handle case mismatches and video tokens."""
    s = name_str.lower()
    # Strip common extensions out before alphanumeric flattening
    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".mp4", ".dat"]:
        s = s.replace(ext, "")
    s = s.replace("frame", "fr")
    return "".join(c for c in s if c.isalnum())


def _index_images(root: Path):
    idx = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            idx.setdefault(p.name, p)
            idx.setdefault(str(p.relative_to(root)), p)
            # Add a normalized key to match against variations in the .dat tokens
            idx.setdefault(normalize_name(p.name), p)
    return idx


def parse_dat_files(root: Path):
    """Yield (image_path, [(x,y,w,h), ...]) from OpenCV cascade .dat files.
    Only positive .dat files have object counts > 0."""
    img_index = _index_images(root)
    for dat in root.rglob("*.dat"):
        for line in dat.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            toks = line.split()
            if len(toks) < 6:
                continue
                
            n = None
            img_token = None
            coords = []
            
            # Robustly find n (number of bounding boxes) by working backwards.
            # OpenCV lines end with 4*n coordinates preceded by the integer n.
            # Searching backwards (from largest possible n down to 1) prevents 
            # spaces in filenames from breaking the parser.
            for possible_n in range(len(toks) // 4, 0, -1):
                idx = len(toks) - 1 - 4 * possible_n
                if idx >= 0:
                    try:
                        if int(toks[idx]) == possible_n:
                            n = possible_n
                            img_token = " ".join(toks[:idx])
                            coords = list(map(float, toks[idx+1:]))
                            break
                    except ValueError:
                        continue
                        
            if n is None or img_token is None:
                continue
                
            boxes = [tuple(coords[i:i + 4]) for i in range(0, len(coords), 4)]
            
            # Try matching via raw name, relative path, or normalized alphanumeric string
            src = (img_index.get(Path(img_token).name) or 
                   img_index.get(img_token) or 
                   img_index.get(normalize_name(Path(img_token).name)))
                   
            if src is None or not boxes:
                continue
            yield src, boxes


def convert_dat_to_coco(root: Path):
    if coco_annotations_path.exists():
        print(f"COCO already exists: {coco_annotations_path}")
        return
    from PIL import Image

    coco_images_path.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    seen = {}
    img_id, ann_id = 1, 1

    for src, boxes in parse_dat_files(root):
        if src.name not in seen:
            try:
                with Image.open(src) as im:
                    w, h = im.size
            except Exception:
                continue
            shutil.copy(src, coco_images_path / src.name)
            images.append({"id": img_id, "file_name": src.name, "width": w, "height": h})
            seen[src.name] = img_id
            img_id += 1
        for (x, y, bw, bh) in boxes:
            annotations.append({
                "id": ann_id,
                "image_id": seen[src.name],
                "category_id": 1,
                "bbox": [x, y, bw, bh],
                "area": abs(bw * bh),
                "iscrowd": 0,
            })
            ann_id += 1

    if not images:
        raise RuntimeError(
            "Parsed no annotated images. Check the .dat format/paths against parse_dat_files."
        )
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish"}],
    }
    coco_annotations_path.write_text(json.dumps(coco))
    print(f"Built COCO: {len(images)} images, {len(annotations)} boxes")


def main():
    # 1. DOWNLOAD
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    # 2. PROCESS
    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_dat_to_coco(raw_download_path)
    compress_annotations_to_single_category(
        coco_annotations_path, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=coco_images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    # 3. PREVIEW
    save_preview_image(coco_images_path, compressed_annotations_path, DATASET_SHORTNAME)

    # 4. SPLIT
    # set(), not list: the predicate below is a membership test run once
    # per image, which is O(n^2) against a list (salmon is 1.39M images).
    train_image_names = set(get_train_images_with_random_splitting(coco_images_path))
    should_include = lambda image_name: image_name in train_image_names

    train_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.train_dataset_suffix}"
    )
    val_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.val_dataset_suffix}"
    )
    train_dataset_path.mkdir(parents=True)
    val_dataset_path.mkdir(parents=True)

    split_coco_dataset_into_train_validation(
        coco_images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_include,
    )


if __name__ == "__main__":
    main()