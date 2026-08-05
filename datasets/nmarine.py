"""
N-MARINE — Newfoundland Marine Refuge Fish Classification Dataset
Source: Canada Open Government Portal
        https://ouvert.canada.ca/data/dataset/2ae46860-f82a-4127-bb1f-b02e36ef6a70
Split logic: By source video (filenames encode video id + frame index)
Categories kept: fish (filter out non-fish marine taxa if any) -> single 'fish'
"""

import csv
import json
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    split_coco_dataset_into_train_validation,
    save_preview_image,
)

DATASET_SHORTNAME = "nmarine"

# Direct resource download URLs from the Open Gov portal page
NMARINE_URLS = [
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/nmarine_csv.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/data-dictionary_dictionnaire-de-donn%C3%A9es.csv",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-16_P1.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-16_P2.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-17.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P1.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P2.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P3.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P4.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P5.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P6.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P7.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-19_P8.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-21_P1.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-21_P2.zip",
    "https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/2ae46860-f82a-4127-bb1f-b02e36ef6a70/attachments/2021-07-21_P3.zip"
]

# Every taxon here is a fish except Buccinum undatum, the common whelk -- a sea
# snail, and 869 of the 17,685 train boxes were teaching the detector it was a
# fish. The two skates (Amblyraja radiata, Bathyraja spinicauda) are
# cartilaginous fish and stay.
CATEGORIES_FILTER = [
    "Gadus morhua",
    "Macrourus berglax",
    "Hippoglossus hippoglossus",
    "Sebastes mentella",
    "Amblyraja radiata",
    "Anarhichas lupus",
    "Bathyraja spinicauda",
    "Anarhichas denticulatus",
]

CSV_FILENAME_KEYS = ["img", "image", "filename"]
CSV_LABEL_KEYS = ["species", "marine_class", "label", "class"]
CSV_XYWH_KEYS = ("x", "y", "w", "h")
CSV_CORNER_KEYS = ("TL_x", "TL_y", "BR_x", "BR_y")
IMG_W, IMG_H = 1920, 1080

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if any(download_path.rglob("*.csv")):
        print("Data already present")
        return
    if not NMARINE_URLS:
        raise NotImplementedError(
            "Populate NMARINE_URLS with the resource download links from the Open Gov "
            f"portal page, or place the extracted data in {download_path}."
        )
    for url in NMARINE_URLS:
        name = url.split("/")[-1].split("?")[0] or "nmarine_resource"
        dest = download_path / name
        if not dest.exists():
            print(f"Downloading {name}...")
            download_file(url, dest)
        if dest.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}:
            print(f"Extracting {name}...")
            extract_downloaded_file(dest, download_path)


def _first_key(row: dict, keys):
    lower = {k.lower(): k for k in row}
    for k in keys:
        if k.lower() in lower:
            return lower[k.lower()]
    return None


def _index_images(root: Path):
    """Map basename -> path for all images (frames are organized by video folder)."""
    idx = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            idx.setdefault(p.name, p)
    return idx


def convert_csv_to_coco(root: Path):
    if coco_annotations_path.exists():
        print(f"COCO already exists: {coco_annotations_path}")
        return
    import shutil

    coco_images_path.mkdir(parents=True, exist_ok=True)
    img_index = _index_images(root)

    images, annotations, categories = [], [], {}
    file_to_imgid = {}
    img_id, ann_id = 1, 1

    csv_files = list(root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV annotation files under {root}")

    for csv_path in csv_files:
        if "dictionary" in csv_path.name.lower() or "dictionnaire" in csv_path.name.lower():
            continue

        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                continue
            fkey = _first_key({c: 1 for c in reader.fieldnames}, CSV_FILENAME_KEYS)
            lkey = _first_key({c: 1 for c in reader.fieldnames}, CSV_LABEL_KEYS)
            if fkey is None:
                print(f"Skipping {csv_path.name}: no filename column in {reader.fieldnames}")
                continue

            video_dir = next((d for d in root.rglob(csv_path.stem) if d.is_dir()), csv_path.parent)
            for row in reader:
                fname = Path(row[fkey]).name
                src = next(iter(video_dir.rglob(fname)), None)

                if src is None:
                    src = img_index.get(fname)

                uniq = f"{csv_path.stem}__{fname}"
                if uniq not in file_to_imgid:
                    new_name = f"{csv_path.stem}_{fname}"
                    shutil.copy(src, coco_images_path / new_name)
                    images.append({"id": img_id, "file_name": new_name,
                                   "width": IMG_W, "height": IMG_H})
                    file_to_imgid[uniq] = img_id
                    img_id += 1

                # parse box (prefer xywh, else corners)
                try:
                    if all(k in row for k in CSV_XYWH_KEYS):
                        x, y, w, h = (float(row[CSV_XYWH_KEYS[0]]), float(row[CSV_XYWH_KEYS[1]]),
                                      float(row[CSV_XYWH_KEYS[2]]), float(row[CSV_XYWH_KEYS[3]]))
                    elif all(k in row for k in CSV_CORNER_KEYS):
                        x1, y1, x2, y2 = (float(row[CSV_CORNER_KEYS[0]]), float(row[CSV_CORNER_KEYS[1]]),
                                          float(row[CSV_CORNER_KEYS[2]]), float(row[CSV_CORNER_KEYS[3]]))
                        x, y, w, h = min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)
                    else:
                        raise KeyError("no recognizable box columns")
                except (KeyError, ValueError) as e:
                    raise RuntimeError(
                        f"Could not parse a box from {csv_path.name}; columns were "
                        f"{list(row.keys())}. Adjust CSV_XYWH_KEYS/CSV_CORNER_KEYS. ({e})"
                    )

                label = row[lkey] if lkey else "fish"
                if label not in categories:
                    categories[label] = len(categories) + 1
                annotations.append({
                    "id": ann_id,
                    "image_id": file_to_imgid[uniq],
                    "category_id": categories[label],
                    "bbox": [x, y, w, h],
                    "area": abs(w * h),
                    "iscrowd": 0,
                })
                ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": v, "name": k} for k, v in categories.items()],
    }
    coco_annotations_path.write_text(json.dumps(coco))
    print(f"Built COCO: {len(images)} images, {len(annotations)} boxes, "
          f"categories={list(categories)}")


def get_train_images_by_video(image_folder: Path) -> list[str]:
    """Filenames are '<video>_<frame>'; split whole videos."""
    imgs = [p for p in image_folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    videos = {}
    for p in imgs:
        key = p.name.rsplit("_", 1)[0]
        videos.setdefault(key, []).append(p.name)
    import random
    keys = sorted(videos)
    random.seed(settings.random_state)
    random.shuffle(keys)
    n_train = max(1, int(len(keys) * (1 - settings.train_val_split_ratio)))
    return [n for k in keys[:n_train] for n in videos[k]]


def main():
    # 1. DOWNLOAD
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    # 2. PROCESS
    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_csv_to_coco(raw_download_path)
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
    train_image_names = set(get_train_images_by_video(coco_images_path))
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
