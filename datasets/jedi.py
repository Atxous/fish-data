"""
J-EDI Organism Detection Dataset (JODD)
Source: https://www.godac.jamstec.go.jp/jedi/e/dataset/jedi_organism_detection_dataset.html
        (CC BY-NC 4.0; copyright JAMSTEC)
Split logic: By source dive, parsed from the filename
Categories kept: fish-relevant only (see CATEGORIES_FILTER) — compressed to 'fish'

JODD ships three independent COCO splits (coco_train_data / coco_valid_data /
coco_test_data), each with its own images folder and its own ids starting at 0.
All three are merged here and re-split by dive.
"""

import json
import random
import re
import shutil
from pathlib import Path

from datasets.settings import Settings
from datasets.utils import (
    download_file,
    extract_downloaded_file,
    compress_annotations_to_single_category,
    add_dataset_shortname_prefix_to_image_names,
    remove_dataset_shortname_prefix_from_image_filename,
    get_train_images_with_random_splitting,
    split_coco_dataset_into_train_validation,
    save_preview_image,
)

DATASET_SHORTNAME = "jedi"
JODD_URL = "https://www.godac.jamstec.go.jp/jedi/j/dataset/download/JediOrganismDetectionDataset.zip"
# JODD splits cartilaginous fish out of "fish" into their own classes, so
# keeping only "fish" left 130 sharks and rays unlabelled -- 46 images ended up
# marked empty while containing an obvious shark. All three are fish.
CATEGORIES_FILTER = ["fish", "shark", "ray"]

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
images_path = processing_dir / settings.images_folder_name
merged_annotations_path = processing_dir / "merged_annotations.json"
compressed_annotations_path = processing_dir / "compressed_annotations.json"

# Dive id is the leading token of the filename: 2K0262OUTUM105_120.jpg -> 2K0262,
# HPD0904CCDDB2015_90.jpg -> HPD0904, KAIKO0351TV1SV3_270.jpg -> KAIKO0351.
DIVE_ID_PATTERN = re.compile(r"^\d*[A-Za-z]+\d+")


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


def _resolve_image_path(split_images_path: Path, file_name: str) -> Path | None:
    """Locate one image of a split on disk, or None if it isn't there.

    Also accepts the already-prefixed name: add_dataset_shortname_prefix_to_image_names
    renames whatever folder it is pointed at, so a previous run may have renamed
    the raw files in place."""
    name = Path(file_name).name
    for candidate in (split_images_path / name, split_images_path / f"{DATASET_SHORTNAME}_{name}"):
        if candidate.exists():
            return candidate
    return None


def _find_images_path(coco_json_path: Path, coco: dict, root: Path) -> Path:
    sample = coco["images"][0]["file_name"]
    for cand in (coco_json_path.parent / "images", coco_json_path.parent, coco_json_path.parent.parent):
        if _resolve_image_path(cand, sample) is not None:
            return cand
    hits = list(root.rglob(Path(sample).name))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(f"Could not locate images for {sample} under {root}")


def _find_coco_splits(root: Path) -> list[tuple[Path, Path]]:
    """Every (coco json, images folder) pair in the download.

    This used to stop at the first json rglob happened to yield, which ingested
    one of the three splits and silently dropped the other two -- 5711 of the
    8151 images -- with which split survived depending on the filesystem's
    listing order."""
    splits = []
    for coco_json_path in sorted(root.rglob("*.json")):
        try:
            coco = json.loads(coco_json_path.read_text())
        except Exception:
            continue
        if not (isinstance(coco, dict) and "images" in coco and "annotations" in coco):
            continue
        splits.append((coco_json_path, _find_images_path(coco_json_path, coco, root)))
    if not splits:
        raise FileNotFoundError(f"No COCO json found under {root}")
    return splits


def merge_coco_splits(root: Path, output_path: Path) -> None:
    """Merge every JODD split into one COCO file, staging all their images into a
    single folder so the merged file_names stay resolvable.

    Image and annotation ids are renumbered from scratch because each split
    numbers its own from 0; annotations follow their image's new id."""
    if output_path.exists():
        print(f"Merged annotations already exist at {output_path}")
        return

    images_path.mkdir(parents=True, exist_ok=True)

    merged = {"info": {}, "licenses": [], "categories": [], "images": [], "annotations": []}
    staged_sources = {}
    next_image_id = 1
    next_annotation_id = 1
    missing_images = 0

    for coco_json_path, split_images_path in _find_coco_splits(root):
        coco = json.loads(coco_json_path.read_text())

        if not merged["categories"]:
            merged["info"] = coco.get("info", {})
            merged["licenses"] = coco.get("licenses", [])
            merged["categories"] = coco["categories"]
            print("Categories present:", [c["name"] for c in coco["categories"]])
        else:
            assert {(c["id"], c["name"]) for c in coco["categories"]} == {
                (c["id"], c["name"]) for c in merged["categories"]
            }, f"{coco_json_path} uses a different category set than the other splits"

        image_id_map = {}
        for image in coco["images"]:
            source_image_path = _resolve_image_path(split_images_path, image["file_name"])
            if source_image_path is None:
                missing_images += 1
                continue

            # The three splits use disjoint basenames today, so one flat folder is
            # enough. Disambiguate anyway if that ever stops being true, otherwise
            # one image would silently stand in for another split's annotations.
            staged_name = source_image_path.name
            if staged_sources.get(staged_name, source_image_path) != source_image_path:
                staged_name = f"{split_images_path.parent.name}_{staged_name}"
            staged_sources[staged_name] = source_image_path

            staged_image_path = images_path / staged_name
            if not staged_image_path.exists():
                shutil.copy2(source_image_path, staged_image_path)

            image_id_map[image["id"]] = next_image_id
            image["id"] = next_image_id
            image["file_name"] = staged_name
            next_image_id += 1
            merged["images"].append(image)

        kept_annotations = 0
        for annotation in coco["annotations"]:
            if annotation["image_id"] not in image_id_map:
                continue
            annotation["image_id"] = image_id_map[annotation["image_id"]]
            annotation["id"] = next_annotation_id
            next_annotation_id += 1
            merged["annotations"].append(annotation)
            kept_annotations += 1

        print(
            f"  {coco_json_path.parent.name}: {len(image_id_map)}/{len(coco['images'])} images, "
            f"{kept_annotations}/{len(coco['annotations'])} annotations"
        )

    if missing_images:
        print(f"Skipped {missing_images} images listed in the COCO files but missing on disk")
    print(f"Merged {len(merged['images'])} images, {len(merged['annotations'])} annotations")

    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)


def get_train_images_by_dive(image_folder: Path) -> list[str]:
    """JODD frames are stills pulled from JAMSTEC dive videos, and the dive id is
    the leading token of the filename. Hold out whole dives so near-identical
    frames of the same seafloor can't straddle the split. Falls back to random if
    the filenames stop encoding a dive.

    The previous key ("_".join(stem.split("_")[:-1])) kept the whole video-segment
    id, which is all but unique per frame: 8061 groups for 8151 images, i.e. a
    per-image random split wearing a grouped split's clothes."""
    imgs = [p for p in image_folder.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
    if not imgs:
        return []
    dives = {}
    for p in imgs:
        stem = remove_dataset_shortname_prefix_from_image_filename(p.stem, DATASET_SHORTNAME)
        match = DIVE_ID_PATTERN.match(stem)
        key = match.group(0) if match else stem
        dives.setdefault(key, []).append(p.name)
    if len(dives) < 3:  # filename doesn't encode a dive -> fall back to random
        return get_train_images_with_random_splitting(image_folder)
    keys = sorted(dives)
    random.seed(settings.random_state)
    random.shuffle(keys)
    n_train = int(len(keys) * (1 - settings.train_val_split_ratio))
    train = [n for k in keys[:n_train] for n in dives[k]]
    return train


def main():
    # 1. DOWNLOAD
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    # 2. PROCESS
    processing_dir.mkdir(parents=True, exist_ok=True)
    merge_coco_splits(raw_download_path, merged_annotations_path)
    compress_annotations_to_single_category(
        merged_annotations_path, CATEGORIES_FILTER, compressed_annotations_path
    )
    add_dataset_shortname_prefix_to_image_names(
        images_path=images_path,
        annotations_path=compressed_annotations_path,
        dataset_shortname=DATASET_SHORTNAME,
    )

    # 3. PREVIEW
    save_preview_image(images_path, compressed_annotations_path, DATASET_SHORTNAME)

    # 4. SPLIT
    # set(), not list: the predicate below is a membership test run once
    # per image, which is O(n^2) against a list (salmon is 1.39M images).
    train_image_names = set(get_train_images_by_dive(images_path))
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
