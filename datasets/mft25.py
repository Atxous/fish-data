"""
MFT25 — Multiple Fish Tracking Dataset 2025
Source: Hugging Face dataset `Vranlee/MFT25` (~1.82 GB)
Split logic: By video sequence (MOT sequences); frames from one sequence stay together
Categories kept: All (single 'fish' category)
"""

import configparser
import json
import shutil
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    split_coco_dataset_into_train_validation,
    save_preview_image,
    extract_downloaded_file,
)

DATASET_SHORTNAME = "mft25"
HF_REPO_ID = "Vranlee/MFT25"
CATEGORIES_FILTER = None  # all fish

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    
    # Check if the files are already extracted
    if list(download_path.rglob("gt/gt.txt")):
        print("Data already present and extracted.")
        return
        
    from huggingface_hub import snapshot_download

    # Check if we need to download the zip files
    if not list(download_path.rglob("*.zip")):
        print("Downloading MFT25 from Hugging Face (~1.82 GB)...")
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            local_dir=str(download_path),
            local_dir_use_symlinks=False,
            #token=
        )
        
    # Extract any downloaded .zip files
    for zip_file in download_path.rglob("*.zip"):
        print(f"Extracting {zip_file.name}...")
        extract_downloaded_file(zip_file, download_path)


def _find_sequences(root: Path):
    """A sequence dir is any dir containing gt/gt.txt (with an img1/ alongside)."""
    seqs = []
    for gt in root.rglob("gt/gt.txt"):
        seq_dir = gt.parent.parent
        img_dir = seq_dir / "img1"
        if not img_dir.exists():
            # some releases drop frames directly in the seq dir
            img_dir = seq_dir
        seqs.append((seq_dir.name, img_dir, gt))
    if not seqs:
        raise FileNotFoundError(f"No MOT sequences (gt/gt.txt) found under {root}")
    return seqs


def _img_size(seq_dir: Path, img_path: Path):
    ini = seq_dir / "seqinfo.ini"
    if ini.exists():
        cfg = configparser.ConfigParser()
        cfg.read(ini)
        if cfg.has_section("Sequence"):
            try:
                return int(cfg["Sequence"]["imWidth"]), int(cfg["Sequence"]["imHeight"])
            except Exception:
                pass
    from PIL import Image
    with Image.open(img_path) as im:
        return im.size  # (w, h)


def convert_mot_to_coco(root: Path):
    if coco_annotations_path.exists():
        print(f"COCO already exists: {coco_annotations_path}")
        return
    coco_images_path.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    img_id, ann_id = 1, 1

    for seq_name, img_dir, gt in _find_sequences(root):
        frames = {
            int(p.stem): p
            for p in img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".png", ".jpeg"} and p.stem.isdigit()
        }
        if not frames:
            continue
        w, h = _img_size(img_dir.parent if img_dir.name == "img1" else img_dir,
                         next(iter(frames.values())))

        # copy frames into the flat processing images dir, prefixing with sequence
        frame_to_imgid = {}
        for fnum, src in sorted(frames.items()):
            new_name = f"{seq_name}_{src.name}"
            shutil.copy(src, coco_images_path / new_name)
            images.append({
                "id": img_id, "file_name": new_name,
                "width": w, "height": h,
            })
            frame_to_imgid[fnum] = img_id
            img_id += 1

        for line in gt.read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame = int(float(parts[0]))
            if frame not in frame_to_imgid:
                continue
            x, y, bw, bh = (float(parts[2]), float(parts[3]),
                            float(parts[4]), float(parts[5]))
            # MOT conf flag at index 6: 0 means "ignore"
            if len(parts) >= 7 and parts[6].strip() not in ("", "1"):
                try:
                    if float(parts[6]) == 0:
                        continue
                except ValueError:
                    pass
            annotations.append({
                "id": ann_id,
                "image_id": frame_to_imgid[frame],
                "category_id": 1,
                "bbox": [x, y, bw, bh],
                "area": abs(bw * bh),
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fish"}],
    }
    coco_annotations_path.write_text(json.dumps(coco))
    print(f"Built COCO: {len(images)} images, {len(annotations)} boxes")


def get_train_images_by_sequence(image_folder: Path) -> list[str]:
    """Filenames are '<sequence>_<frame>.jpg' — split whole sequences."""
    imgs = [p for p in image_folder.iterdir()
            if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
    seqs = {}
    for p in imgs:
        key = p.name.rsplit("_", 1)[0]
        seqs.setdefault(key, []).append(p.name)
    import random
    keys = sorted(seqs)
    random.seed(settings.random_state)
    random.shuffle(keys)
    n_train = max(1, int(len(keys) * (1 - settings.train_val_split_ratio)))
    return [n for k in keys[:n_train] for n in seqs[k]]


def main():
    # 1. DOWNLOAD
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    # 2. PROCESS
    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_mot_to_coco(raw_download_path)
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
    train_image_names = set(get_train_images_by_sequence(coco_images_path))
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
