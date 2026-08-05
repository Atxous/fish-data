"""
PomerFish Dataset (PomerFishObj subset)
Source: https://zenodo.org/records/17432128  (CC BY 4.0)
Split logic: By video clip (whole clips held out; see VAL_VIDEOS)
Categories kept: All (compressed to single 'fish' category)
"""

import json
import shutil
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    split_coco_dataset_into_train_validation,
    save_preview_image,
)

DATASET_SHORTNAME = "pomerfish"
POMERFISH_URL = "https://zenodo.org/records/17432128/files/PomerFish.rar?download=1"
CATEGORIES_FILTER = None  # all are fish/salmonids

# Whole clips held out for validation: 3173 of 14989 images (21.2%) and 4373 of
# 21267 boxes (20.6%), picked across the density range so val is not dominated
# by one busy clip.
#
# This used to split frames at random. The frames come from 37 continuous
# videos, so every one of those 37 videos landed in BOTH splits -- 98% of val
# frames had a train frame within 25 frame numbers of the same clip, making val
# a near-copy of train. The clip id is right there in the filename
# (pomerfish_dataset_156_frame_000650.PNG), so grouping was always available.
VAL_VIDEOS = {
    "pomerfish_dataset_116",
    "pomerfish_dataset_148",
    "pomerfish_dataset_154",
    "pomerfish_dataset_143",
    "pomerfish_dataset_120",
}


def video_of(image_name: str) -> str:
    """Clip id for a frame, e.g. pomerfish_dataset_140-2_frame_002448.PNG ->
    pomerfish_dataset_140-2."""
    return Path(image_name).name.split("_frame_")[0]


settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def _extract_rar(rar_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import rarfile

        with rarfile.RarFile(str(rar_path)) as rf:
            rf.extractall(str(dest))
        return
    except Exception as e:
        print(f"rarfile failed ({e}); trying patool...")
    import patoolib

    patoolib.extract_archive(str(rar_path), outdir=str(dest))


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if any(download_path.rglob("*.json")):
        print("Data already downloaded")
        return
    rar_path = download_path / "PomerFish.rar"
    if not rar_path.exists():
        print("Downloading PomerFish from Zenodo...")
        download_file(POMERFISH_URL, rar_path)
    print("Extracting (.rar)...")
    _extract_rar(rar_path, download_path)


def _find_obj_coco_and_images(root: Path):
    """Locate the PomerFishObj COCO json and its image directory under root.
    Picks the JSON whose parsed content has both 'images' and 'annotations'."""
    best = None
    for jp in root.rglob("*.json"):
        try:
            d = json.loads(jp.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "annotations" in d and "images" in d:
            # prefer the Obj (detection) json over any Seg json
            if best is None or "obj" in jp.stem.lower():
                best = jp
    if best is None:
        raise FileNotFoundError(f"No COCO json found under {root}")

    # images dir: the folder containing the files named in the json
    coco = json.loads(best.read_text())
    sample = coco["images"][0]["file_name"]
    for cand in {best.parent, best.parent / "images", best.parent.parent}:
        if (cand / Path(sample).name).exists() or (cand / sample).exists():
            return best, cand
    # fall back: search for the sample image anywhere
    hits = list(root.rglob(Path(sample).name))
    if hits:
        return best, hits[0].parent
    raise FileNotFoundError(f"Could not locate images for {sample} under {root}")


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    coco_json, images_path = _find_obj_coco_and_images(raw_download_path)
    print(f"Using COCO: {coco_json}\nImages dir: {images_path}")

    compress_annotations_to_single_category(
        coco_json, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    save_preview_image(images_path, compressed_annotations_path, DATASET_SHORTNAME)

    should_include = lambda image_name: video_of(image_name) not in VAL_VIDEOS

    train_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.train_dataset_suffix}"
    )
    val_dataset_path = (
        settings.processed_dir / f"{DATASET_SHORTNAME}{settings.val_dataset_suffix}"
    )
    train_dataset_path.mkdir(parents=True)
    val_dataset_path.mkdir(parents=True)

    split_coco_dataset_into_train_validation(
        images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_include,
    )


if __name__ == "__main__":
    main()
