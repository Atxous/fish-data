"""
J-EDI Organism Detection Dataset (JODD)
Source: https://www.godac.jamstec.go.jp/jedi/e/dataset/jedi_organism_detection_dataset.html
        (CC BY-NC 4.0; copyright JAMSTEC)
Split logic: By source video where derivable from filename, else random
Categories kept: fish-relevant only (see CATEGORIES_FILTER) — compressed to 'fish'
"""

import json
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

DATASET_SHORTNAME = "jedi"
JODD_URL = "https://www.godac.jamstec.go.jp/jedi/j/dataset/download/JediOrganismDetectionDataset.zip"
CATEGORIES_FILTER = ["fish"]

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
compressed_annotations_path = processing_dir / "compressed_annotations.json"


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    if any(download_path.rglob("*.json")):
        print("Data already downloaded")
        return
    if JODD_URL is None:
        raise NotImplementedError(
            "Set JODD_URL to the zip link from the JAMSTEC dataset page, or place the "
            f"extracted dataset in {download_path}. (JAMSTEC may gate the file behind a "
            "data-policy click, so the URL isn't hardcoded.)"
        )
    zip_path = download_path / "jodd.zip"
    if not zip_path.exists():
        print("Downloading JODD from JAMSTEC...")
        download_file(JODD_URL, zip_path)
    print("Extracting...")
    extract_downloaded_file(zip_path, download_path)


def _find_coco_and_images(root: Path):
    best = None
    for jp in root.rglob("*.json"):
        try:
            d = json.loads(jp.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "annotations" in d and "images" in d:
            best = jp
            break
    if best is None:
        raise FileNotFoundError(f"No COCO json found under {root}")
    coco = json.loads(best.read_text())
    print("Categories present:", [c["name"] for c in coco["categories"]])
    sample = coco["images"][0]["file_name"]
    for cand in {best.parent, best.parent / "images", best.parent.parent}:
        if (cand / Path(sample).name).exists() or (cand / sample).exists():
            return best, cand
    hits = list(root.rglob(Path(sample).name))
    if hits:
        return best, hits[0].parent
    raise FileNotFoundError(f"Could not locate images for {sample} under {root}")


def get_train_images_by_video(image_folder: Path) -> list[str]:
    """JODD frames are sliced from named survey videos; if the video id is encoded
    in the filename (prefix before the frame index), split by it. Otherwise this
    degrades to random. Adjust the parsing to the real filename scheme."""
    imgs = [p for p in image_folder.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
    if not imgs:
        return []
    videos = {}
    for p in imgs:
        key = "_".join(p.stem.split("_")[:-1]) or p.stem
        videos.setdefault(key, []).append(p.name)
    if len(videos) < 3:  # filename doesn't encode video -> fall back to random
        return get_train_images_with_random_splitting(image_folder)
    import random
    keys = sorted(videos)
    random.seed(settings.random_state)
    random.shuffle(keys)
    n_train = int(len(keys) * (1 - settings.train_val_split_ratio))
    train = [n for k in keys[:n_train] for n in videos[k]]
    return train


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    coco_json, images_path = _find_coco_and_images(raw_download_path)
    compress_annotations_to_single_category(
        coco_json, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    save_preview_image(images_path, compressed_annotations_path, DATASET_SHORTNAME)

    train_image_names = get_train_images_by_video(images_path)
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
        images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_include,
    )


if __name__ == "__main__":
    main()
