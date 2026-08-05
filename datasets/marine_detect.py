"""
Marine Detect Dataset (FishInv only)
Source: Orange-OpenSource marine-detect (https://github.com/Orange-OpenSource/marine-detect)
Split logic: By original dataset split suffix in filename (train / valid / test)
Categories kept: bolbometopon_muricatum, chaetodontidae, cheilinus_undulatus,
    cromileptes_altivelis, fish, haemulidae, lutjanidae, muraenidae, scaridae,
    serranidae

The project publishes two datasets, FishInv and MegaFauna. Only FishInv is used
here -- see WHY MEGAFAUNA IS EXCLUDED below.

The FishInv zip downloads automatically from the project's public Azure blob.
"""

import json
import os
import shutil
from pathlib import Path

from PIL import Image

from datasets.settings import Settings
from datasets.utils import (
    split_coco_dataset_into_train_validation,
    compress_annotations_to_single_category,
    convert_coco_annotations_from_0_indexed_to_1_indexed,
    copy_images_to_processing,
    add_dataset_shortname_prefix_to_image_names,
    save_preview_image,
    download_file,
    extract_downloaded_file,
    CompressionType,
)


DATASET_SHORTNAME = "marine_detect"
# "turtle" was in here: sea turtles are reptiles, and it was 2977 boxes (7.9% of
# this dataset) telling the detector a turtle is a fish. "ray" and "shark" were
# also in here; they are cartilaginous fish and would stay, but they are
# MegaFauna's class names and FishInv (see its data.yaml) has no elasmobranch
# class at all, so keeping them would only be noise.
CATEGORIES_FILTER = [
    "bolbometopon_muricatum", "chaetodontidae", "cheilinus_undulatus",
    "cromileptes_altivelis", "fish", "haemulidae", "lutjanidae", "muraenidae",
    "scaridae", "serranidae",
]

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
annotations_path = processing_dir / "annotations.json"
compressed_annotations_path = processing_dir / "annotations_coco_compressed.json"
images_path = processing_dir / "JPEGImages"


# Direct download link published by the Marine Detect project
# (https://github.com/Orange-OpenSource/marine-detect). Azure blob SAS URL,
# valid until 2099. YOLO-format (class cx cy w h, normalized) train/valid/test.
FISHINV_URL = (
    "https://stpubtenakanclyw.blob.core.windows.net/marine-detect/FishInv-dataset.zip"
    "?sv=2022-11-02&ss=bf&srt=co&sp=rltf&se=2099-12-31T18:55:46Z&st=2025-02-03T10:55:46Z"
    "&spr=https,http&sig=w%2FTQzrECsYsjtkBXNnnuFtn%2BC06PkjgLxDgRw%2FaUUKI%3D"
)

# WHY MEGAFAUNA IS EXCLUDED -- please read before adding it back.
#
# 1. MegaFauna is annotated for ray/shark/turtle ONLY. Its 7412 own images have
#    every bony fish left unlabelled, and 802 of them contain no elasmobranch at
#    all, so they enter training as "empty" frames -- roughly half of which hold
#    large, obvious fish. A source annotated for a single taxon cannot be made
#    correct for a single-class "fish" detector; there is no filter that recovers
#    the missing boxes.
# 2. It also overlaps FishInv: 971 basenames are shared and all 971 pairs are
#    byte-identical images. Merging the two emitted each of those pictures twice,
#    with its labels split between the copies (604 labelled only on the FishInv
#    side, 200 only on the MegaFauna side, 141 partially on both), so the same
#    picture appeared once annotated and once as a false negative. Worse, 697 of
#    the 971 are filed under different original splits by the two sources, which
#    put the same image in BOTH train and val.
#
# Dropping MegaFauna removes every duplicate and every train/val leak at once.


def _find_split_root(search_dir: Path) -> Path:
    """Find the directory that directly contains the train/valid splits.

    The zip extracts to notebooks/datasets/<Name>Split/{train,valid,test}/...
    so we search rather than hardcode the nested path."""
    candidates = [search_dir] + [p for p in search_dir.rglob("*") if p.is_dir()]
    for cand in candidates:
        if (cand / "train" / "images").is_dir() and (cand / "valid" / "images").is_dir():
            return cand
    raise FileNotFoundError(f"No train/valid/images split dir found under {search_dir}")


def _download_and_arrange(url: str, target_dir: Path, zip_name: str):
    """Download one Marine Detect zip and lay it out as
    target_dir/{train,valid,test}/{images,labels}."""
    if (target_dir / "train" / "images").is_dir():
        print(f"{target_dir.name} already present, skipping download.")
        return

    download_root = target_dir.parent
    zip_path = download_root / zip_name
    if not zip_path.exists():
        download_file(url, zip_path)

    extract_dir = download_root / f"_extract_{target_dir.name}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    # extract_downloaded_file deletes the zip once extracted.
    extract_downloaded_file(zip_path, extract_dir, CompressionType.ZIP)

    split_root = _find_split_root(extract_dir)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(split_root), str(target_dir))
    shutil.rmtree(extract_dir, ignore_errors=True)
    print(f"Arranged {target_dir.name} at {target_dir}")


def download_data():
    """Download the FishInv dataset and arrange it under
    data/raw/marine_detect/fishinv/."""
    download_path = settings.raw_dir / DATASET_SHORTNAME
    download_path.mkdir(parents=True, exist_ok=True)
    _download_and_arrange(FISHINV_URL, download_path / "fishinv", "FishInv-dataset.zip")


def merge_files(root_dir, images_dir, labels_dir):
    """
    Merges images and labels from train, valid, and test directories into one
    flat pair of folders, tagging each filename with the split it came from so
    dataset_splitting() can recover it. Skips OzFish images.
    """
    datasets = [("train", "train"), ("valid", "valid"), ("test", "test")]

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    ignored_count = 0
    empty_annotation_count = 0
    skip_patterns = ["_L.MP4.", "_R.MP4.", "_L.avi.", "_R.avi."]

    for dataset, suffix in datasets:
        img_src = os.path.join(root_dir, dataset, "images")
        lbl_src = os.path.join(root_dir, dataset, "labels")

        if os.path.exists(img_src):
            for file in os.listdir(img_src):
                if any(pattern in file for pattern in skip_patterns):
                    ignored_count += 1
                    continue
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    name, ext = os.path.splitext(file)
                    new_filename = f"{name}_{suffix}{ext}"
                    shutil.copy2(os.path.join(img_src, file), os.path.join(images_dir, new_filename))

        if os.path.exists(lbl_src):
            for file in os.listdir(lbl_src):
                if any(pattern in file for pattern in skip_patterns):
                    ignored_count += 1
                    continue
                if file.lower().endswith('.txt'):
                    label_path = os.path.join(lbl_src, file)
                    name, ext = os.path.splitext(file)
                    new_filename = f"{name}_{suffix}{ext}"

                    with open(label_path, 'r') as label_file:
                        if not label_file.read().strip():
                            empty_annotation_count += 1
                            continue

                    shutil.copy2(label_path, os.path.join(labels_dir, new_filename))

    print(f"Ignored {ignored_count} OzFish files, excluded {empty_annotation_count} empty annotations")


def convert_to_coco(image_dir, label_dir, output_json, categories):
    """Convert YOLO label text files into a COCO format JSON.

    The Marine Detect labels are standard normalized YOLO: "class cx cy w h"
    with every coordinate in [0, 1]. The previous implementation read them as
    absolute corner coordinates ("x_min y_min x_max y_max"), which produced
    negative/garbage boxes. Here we convert center-form normalized boxes to
    COCO pixel boxes [x, y, w, h] using the image's real dimensions.
    """
    coco_data = {
        "info": {"description": "Dataset in COCO format", "version": "1.0", "year": 2025},
        "images": [],
        "annotations": [],
        "categories": categories,
    }

    n_cats = len(categories)
    image_id = 0
    annotation_id = 0
    skipped_unreadable = 0

    for image_file in sorted(os.listdir(image_dir)):
        if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        image_name = os.path.basename(image_file)
        image_path = os.path.join(image_dir, image_name)
        annotation_file = os.path.splitext(image_name)[0] + ".txt"
        annotation_path = os.path.join(label_dir, annotation_file)

        # Some downloads contain 0-byte / truncated images; skip rather than crash.
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception as e:
            print(f"  skipping unreadable image {image_name}: {e}")
            skipped_unreadable += 1
            continue

        coco_data["images"].append({
            "id": image_id,
            "file_name": image_name,
            "width": width,
            "height": height,
        })

        if os.path.exists(annotation_path) and os.path.getsize(annotation_path) > 0:
            with open(annotation_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    class_id, cx, cy, bw, bh = map(float, parts)
                    class_id = int(class_id)
                    if class_id < 0 or class_id >= n_cats:
                        continue

                    # normalized YOLO center form -> COCO pixel [x, y, w, h]
                    x = (cx - bw / 2) * width
                    y = (cy - bh / 2) * height
                    w = bw * width
                    h = bh * height
                    x = max(0.0, min(x, width))
                    y = max(0.0, min(y, height))
                    w = max(0.0, min(w, width - x))
                    h = max(0.0, min(h, height - y))
                    if w <= 0 or h <= 0:
                        continue

                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id,
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    })
                    annotation_id += 1

        image_id += 1

    with open(output_json, "w") as json_file:
        json.dump(coco_data, json_file, indent=4)

    print(f"COCO annotations saved to {output_json}: {len(coco_data['images'])} images, "
          f"{len(coco_data['annotations'])} boxes, {skipped_unreadable} unreadable skipped")


def create_coco_dataset():
    """Flatten FishInv's train/valid/test folders and convert them to one COCO file."""
    raw_dir = settings.raw_dir / DATASET_SHORTNAME
    # Deliberately not "images"/"labels": those names hold the old two-source
    # merge, which must not be reused now that MegaFauna is excluded.
    images_dir = str(raw_dir / "fishinv_images")
    labels_dir = str(raw_dir / "fishinv_labels")
    fishinv_json = raw_dir / "fishinv_annotations.json"

    images_already_merged = Path(images_dir).exists() and any(Path(images_dir).iterdir())
    if images_already_merged and fishinv_json.exists():
        print("Images already merged and COCO file already built")
        return

    # FishInv's class list, in the order of its data.yaml (the label files store
    # the index, not the name).
    fishinv_categories = [
        {"id": 0, "name": "bolbometopon_muricatum"},
        {"id": 1, "name": "chaetodontidae"},
        {"id": 2, "name": "cheilinus_undulatus"},
        {"id": 3, "name": "cromileptes_altivelis"},
        {"id": 4, "name": "fish"},
        {"id": 5, "name": "haemulidae"},
        {"id": 6, "name": "lutjanidae"},
        {"id": 7, "name": "muraenidae"},
        {"id": 8, "name": "scaridae"},
        {"id": 9, "name": "serranidae"},
        {"id": 10, "name": "urchin"},
        {"id": 11, "name": "giant_clam"},
        {"id": 12, "name": "sea_cucumber"},
        {"id": 13, "name": "crown_of_thorns"},
        {"id": 14, "name": "lobster"},
    ]

    merge_files(str(raw_dir / "fishinv"), images_dir, labels_dir)
    convert_to_coco(images_dir, labels_dir, str(fishinv_json), fishinv_categories)


def processing():
    processing_dir.mkdir(parents=True, exist_ok=True)
    create_coco_dataset()

    images_path.mkdir(parents=True, exist_ok=True)
    copy_images_to_processing(
        DATASET_SHORTNAME, settings.raw_dir / DATASET_SHORTNAME / "fishinv_images"
    )

    shutil.copy(
        str(settings.raw_dir / DATASET_SHORTNAME / "fishinv_annotations.json"),
        str(annotations_path),
    )

    annotations_1_indexed_path = processing_dir / "annotations_coco_1_indexed.json"
    convert_coco_annotations_from_0_indexed_to_1_indexed(
        annotations_path, annotations_1_indexed_path
    )

    compress_annotations_to_single_category(
        annotations_1_indexed_path, CATEGORIES_FILTER, compressed_annotations_path
    )

    add_dataset_shortname_prefix_to_image_names(
        images_path, compressed_annotations_path, DATASET_SHORTNAME
    )


def dataset_splitting():
    # Keep original dataset split from filename suffix. No FishInv basename ends
    # in _train/_valid/_test itself, so the suffix merge_files appended is always
    # the last "_" separated token. FishInv's own test split joins val.
    should_the_image_be_included_in_train_set = (
        lambda image_path: Path(image_path).stem.split("_")[-1] == "train"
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
        images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_the_image_be_included_in_train_set,
    )


def main():
    # 1. DOWNLOAD
    download_data()

    # 2. PROCESS
    processing()

    # 3. PREVIEW
    save_preview_image(images_path, compressed_annotations_path, DATASET_SHORTNAME)

    # 4. SPLIT
    dataset_splitting()


if __name__ == "__main__":
    main()
