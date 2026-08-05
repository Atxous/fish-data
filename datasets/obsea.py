"""
OBSEA Coastal Fish Dataset
Source: Zenodo (CC BY) — OBSEA underwater observatory, NW Mediterranean
Split logic: By capture day (every fifth day held out; see get_val_capture_days)
Categories kept: All fish species (compressed to single 'fish' category)
"""

import json
import re
from pathlib import Path

import supervision as sv

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    split_coco_dataset_into_train_validation,
    save_preview_image,
)

DATASET_SHORTNAME = "obsea"
OBSEA_URL = "https://zenodo.org/records/14888440/files/obsea_split_YOLO.zip?download=1"
# Not all 23 source classes are fish: "Diver" (693 boxes) and "Octopus vulgaris"
# (108) were being relabelled as fish. Divers are the worst of it -- 169 of the
# 312 boxes covering more than a quarter of their frame are divers, and the
# eight largest boxes in train are full-frame close-ups of a wetsuit. Rays
# (Myliobatidae) and moray (Muraena helena) are fish and stay.
CATEGORIES_FILTER = [
    "Chromis chromis", "Coris julis", "Dactylopterus volitans", "Dentex dentex",
    "Diplodus cervinus", "Diplodus puntazzo", "Diplodus sargus", "Diplodus vulgaris",
    "Epinephelus costae", "Epinephelus marginatus", "Mullus surmuletus",
    "Muraena helena", "Myliobatidae", "Oblada melanura", "Parablennius gattorugine",
    "Sarpa salpa", "Sciaena umbra", "Seriola dumerili", "Serranus cabrilla",
    "Sparus aurata", "Symphodus mediterraneus",
]

IMAGES_SUBDIR = "images"
LABELS_SUBDIR = "labels"
DATA_YAML = "data.yaml"

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if any(download_path.iterdir()):
        print("Data already present")
        return
    if OBSEA_URL is None:
        raise NotImplementedError(
            "Set OBSEA_URL to the Zenodo dataset zip (images + YOLO labels). "
            "Check records 14910365 / 14916451 to find the one with imagery, not the "
            f"model weights or detections CSV. Or extract manually into {download_path}."
        )
    zip_path = download_path / "obsea.zip"
    if not zip_path.exists():
        print("Downloading OBSEA from Zenodo...")
        download_file(OBSEA_URL, zip_path)
    print("Extracting...")
    extract_downloaded_file(zip_path, download_path)


def _resolve_yolo_dirs(root: Path):
    base = next((p for p in root.rglob("data.yaml")), None)
    if base is None:
        raise FileNotFoundError(f"No data.yaml under {root}")
    base = base.parent
    splits = [d for d in (base/"train", base/"valid", base/"test") if d.exists()]
    return base, splits, base / "data.yaml"


def drop_empty_label_files(labels_dir: Path):
    """Background frames have empty .txt labels; from_yolo/as_coco can choke on them."""
    removed = 0
    for txt in Path(labels_dir).glob("*.txt"):
        if txt.stat().st_size == 0 or not txt.read_text().strip():
            txt.unlink()
            removed += 1
    print(f"Dropped {removed} empty label files")


def convert_yolo_to_coco(root: Path):
    if coco_annotations_path.exists():
        print(f"COCO already exists: {coco_annotations_path}"); return
    base, splits, data_yaml = _resolve_yolo_dirs(root)
    coco_images_path.mkdir(parents=True, exist_ok=True)

    merged = None
    for sp in splits:
        imgs = sp/"images" if (sp/"images").exists() else sp
        lbls = sp/"labels" if (sp/"labels").exists() else sp
        drop_empty_label_files(lbls)
        ds = sv.DetectionDataset.from_yolo(str(imgs), str(lbls), str(data_yaml))
        merged = ds if merged is None else sv.DetectionDataset.merge([merged, ds])
    merged.as_coco(str(coco_images_path), str(coco_annotations_path))

def capture_day(image_name: str) -> str:
    """Capture day for a frame, used as the split group.

    Filenames are not uniform: most are 20240318-220036-IPC608_8B64_165.jpg, but
    the archive also carries 2023-10-16_Mero_frame6.jpg, captura_cam2160923130043
    (a yymmdd stamp) and OBSEA_2_frame70.jpg clips with no date at all. The last
    of those fall back to the clip name, which groups them just as well.
    """
    name = Path(image_name).name
    match = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", name)
    if match:
        return "".join(match.groups())
    match = re.search(r"captura_cam\d?(\d{2})(\d{2})(\d{2})", name)
    if match:
        return "20" + "".join(match.groups())
    return name.split("_frame")[0]


def get_val_capture_days(annotations_path: Path) -> set:
    """Every fifth capture day, held out whole.

    This replaced a random per-image split. OBSEA is a fixed cabled observatory
    shooting time-lapse, so consecutive frames are near-identical; splitting
    images at random put 60% of val frames directly next to a train frame and
    made val a near-copy of train. Holding out whole days keeps the two sides
    temporally separated.

    Offset 2 of 5 is picked because it lands closest to the configured 20% ratio
    (20.7% of images, 19.9% of boxes); the other offsets range from 15% to 32%.
    """
    with open(annotations_path, "r") as f:
        coco_data = json.load(f)
    days = sorted({capture_day(image["file_name"]) for image in coco_data["images"]})
    return {day for index, day in enumerate(days) if index % 5 == 2}


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_yolo_to_coco(raw_download_path)
    compress_annotations_to_single_category(
        coco_annotations_path, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=coco_images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    save_preview_image(coco_images_path, compressed_annotations_path, DATASET_SHORTNAME)

    val_days = get_val_capture_days(compressed_annotations_path)
    print(f"Holding out {len(val_days)} capture days for validation")
    should_include = lambda image_name: capture_day(image_name) not in val_days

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
