"""
Salmon Computer Vision Dataset
Source: https://github.com/Salmon-Computer-Vision/salmon-computer-vision
Split logic: By video/source (filename prefix), falling back to random
Categories kept: All (compressed to single 'fish' category)
"""

import os
import random
from pathlib import Path

import supervision as sv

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

# Set this to a direct, downloadable archive link to fully automate the fetch.
# Leave as None to require a manual placement of the extracted data.
SALMON_ARCHIVE_URL = "https://www.dropbox.com/scl/fo/rr8ht49arklvda1l6suuf/AKUVdaJv77b3gC9YpPvJSLE/yolov6_salmon.tar.gz?rlkey=u3yqhlpwkbxqtdhqwounb2cds&dl=1"

# Layout of the extracted dataset (edit to match the release you download).
IMAGES_SUBDIR = "images"
LABELS_SUBDIR = "labels"
DATA_YAML = "data.yaml"

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
coco_annotations_1_indexed = processing_dir / "salmon_1_indexed_annotations.json"
compressed_annotations_path = processing_dir / "annotations_coco_compressed.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    # if any(download_path.iterdir()):
    #     print("Data already present, skipping download")
    #     return

    if SALMON_ARCHIVE_URL is None:
        raise NotImplementedError(
            "Salmon Computer Vision imagery (~100 GB) is hosted on Dropbox and "
            "cannot be fetched from a single static URL. Either set "
            "SALMON_ARCHIVE_URL to a direct archive link, or manually extract "
            f"the object-detection dataset into {download_path}."
        )

    archive_path = download_path / "salmon.tar.gz"
    # print("Downloading Salmon Computer Vision archive (large)...")
    # download_file(SALMON_ARCHIVE_URL, archive_path)
    print("Extracting...")
    extract_downloaded_file(archive_path, download_path, CompressionType.TAR)


def _resolve_yolo_dirs(raw_path: Path):
    """Find the images dir, labels dir, and data.yaml under the raw download,
    tolerating a single nested top-level folder."""
    candidates = [raw_path] + [p for p in raw_path.iterdir() if p.is_dir()]
    for base in candidates:
        images = base / IMAGES_SUBDIR
        labels = base / LABELS_SUBDIR
        yaml = base / DATA_YAML
        if images.exists() and labels.exists() and yaml.exists():
            return images, labels, yaml
    raise FileNotFoundError(
        f"Could not locate {IMAGES_SUBDIR}/, {LABELS_SUBDIR}/ and {DATA_YAML} "
        f"under {raw_path}. Adjust the *_SUBDIR / DATA_YAML constants."
    )


def convert_yolo_to_coco(raw_path: Path):
    if coco_annotations_path.exists():
        print(f"COCO dataset already exists: {coco_annotations_path}")
        return
    images_dir, labels_dir, data_yaml = _resolve_yolo_dirs(raw_path)
    dataset = sv.DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(data_yaml),
    )
    coco_images_path.mkdir(parents=True, exist_ok=True)
    dataset.as_coco(str(coco_images_path), str(coco_annotations_path))


def get_train_images_by_video(image_folder: Path) -> list[str]:
    """Split by source video so frames from one clip don't straddle train/val.
    Video id is taken as everything before the last underscore-frame index;
    adjust the parsing to match the actual filename scheme of your release."""
    all_images = list(image_folder.glob("*.jpg"))
    videos = {}
    for img in all_images:
        stem = img.stem
        # e.g. "<dataset>_<river>_<video>_000123" -> video key drops frame index
        video_key = "_".join(stem.split("_")[:-1]) or stem
        videos.setdefault(video_key, []).append(img.name)

    video_keys = sorted(videos)
    random.seed(settings.random_state)
    random.shuffle(video_keys)
    train_ratio = 1 - settings.train_val_split_ratio
    n_train = int(len(video_keys) * train_ratio)
    train_videos = set(video_keys[:n_train])

    train_images = []
    for k in train_videos:
        train_images.extend(videos[k])
    return train_images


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

    train_image_names = get_train_images_by_video(coco_images_path)
    should_the_image_be_included_in_train_set = (
        lambda image_name: image_name in train_image_names
    )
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
        should_the_image_be_included_in_train_set,
    )


if __name__ == "__main__":
    main()
