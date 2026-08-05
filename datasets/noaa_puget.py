"""
NOAA Puget Sound Nearshore Fish Dataset
Source: https://storage.googleapis.com/public-datasets-lila/noaa-psnf/
Split logic: By deployment location (three of the ten locations held out)
Categories kept: fish
"""

import json
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    CompressionType,
    compress_annotations_to_single_category,
    split_coco_dataset_into_train_validation,
    add_dataset_shortname_prefix_to_image_names,
    convert_coco_annotations_from_0_indexed_to_1_indexed,
    save_preview_image,
)


DATASET_SHORTNAME = "noaa_puget"
CATEGORIES_FILTER = ["fish"]

settings = Settings()


def clean_annotations(annotations_path: Path):
    with open(annotations_path, "r") as f:
        annotations = json.load(f)

    cleaned_annotations = []
    print(f"Number of annotations: {len(annotations['annotations'])}")

    for annotation in annotations["annotations"]:
        if "bbox" not in annotation or len(annotation["bbox"]) == 0:
            print(f"No bbox found for {annotation['image_id']}")
        else:
            cleaned_annotations.append(annotation)

    annotations["annotations"] = cleaned_annotations

    with open(annotations_path, "w") as f:
        print(f"Number of annotations: {len(annotations['annotations'])}")
        json.dump(annotations, f)


def download_data(data_dir: Path):
    data_dir.mkdir(exist_ok=True, parents=True)

    data_url = "https://storage.googleapis.com/public-datasets-lila/noaa-psnf/noaa_estuary_fish-images.zip"
    annotations_url = "https://storage.googleapis.com/public-datasets-lila/noaa-psnf/noaa_estuary_fish-annotations-2023.08.19.zip"

    data_path_zip = data_dir / "images.zip"
    annotations_path_zip = data_dir / "annotations.zip"

    print("Extracting data...")
    download_file(data_url, data_path_zip)
    download_file(annotations_url, annotations_path_zip)

    extract_downloaded_file(data_path_zip, data_dir, CompressionType.ZIP)
    extract_downloaded_file(annotations_path_zip, data_dir, CompressionType.ZIP)


# Deployment locations held out for validation. Three of the ten locations in
# the raw COCO, chosen to land near the configured 20% val ratio:
# 7053 + 6131 + 2920 = 16104 of 77689 images (20.7%), 9869 of 56158 boxes.
#
# This used to split on filename token [2], described as a "camera". It is not a
# camera -- filenames look like SD11_227_6_26_2017_1_73.73.jpg, so token [2] is
# the MONTH of the capture date. That yielded 7 groups (months 3-8, with August
# present as both "8" and "08") and put months {5, 08} in val: 3456 images
# carrying just 126 boxes, a 96.4% empty val set that could not measure a
# detector. Worse, the group list came from a set(), so its iteration order --
# and therefore the split itself -- changed with PYTHONHASHSEED regardless of
# random_state; observed val fractions ranged from 5% to 53% across seeds.
#
# Listing the held-out locations explicitly keeps the split deterministic and
# reviewable, which train_test_split over a set() never was.
VAL_LOCATIONS = {
    "loc_bcb89731-1207-11ed-9917-5cf3706028c2",
    "loc_bca6b86b-1207-11ed-b9f9-5cf3706028c2",
    "loc_bcc8a0b0-1207-11ed-b5a0-5cf3706028c2",
}


def get_location_by_filename(annotations_path: Path) -> dict:
    """Map image file name -> deployment location id, from the COCO 'location'
    field the raw NOAA export carries on every image record."""
    with open(annotations_path, "r") as f:
        coco_data = json.load(f)
    return {
        Path(image["file_name"]).name: image.get("location")
        for image in coco_data["images"]
    }


def main():
    # 1. DOWNLOAD
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    raw_images_path = raw_download_path / settings.images_folder_name
    raw_annotations_path = raw_download_path / "noaa_estuary_fish-2023.08.19.json"

    if not raw_images_path.exists() or not raw_annotations_path.exists():
        raw_download_path.mkdir(parents=True, exist_ok=True)
        download_data(raw_download_path)

    # 2. PROCESS
    processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
    processing_dir.mkdir(parents=True, exist_ok=True)

    annotations_path_1_indexed = (
        processing_dir / "noaa_puget_annotations_1_indexed.json"
    )
    convert_coco_annotations_from_0_indexed_to_1_indexed(
        raw_annotations_path, annotations_path_1_indexed
    )

    compressed_annotations_path = (
        processing_dir / "noaa_puget_compressed_annotations.json"
    )
    compressed_annotations_path = compress_annotations_to_single_category(
        annotations_path_1_indexed, CATEGORIES_FILTER, compressed_annotations_path
    )

    add_dataset_shortname_prefix_to_image_names(
        images_path=raw_images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    # 3. PREVIEW
    save_preview_image(raw_images_path, compressed_annotations_path, DATASET_SHORTNAME)

    # 4. SPLIT
    location_by_filename = get_location_by_filename(compressed_annotations_path)
    print(f"Held-out validation locations: {sorted(VAL_LOCATIONS)}")
    should_the_image_be_included_in_train_set = (
        lambda image_name: location_by_filename.get(Path(image_name).name)
        not in VAL_LOCATIONS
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
        raw_images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_the_image_be_included_in_train_set,
    )


if __name__ == "__main__":
    main()
