import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Callable

from datasets.settings import Settings


settings = Settings()


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink src -> dst to avoid duplicating image bytes (the images are
    read-only in this pipeline, so a hardlink is safe and uses no extra disk).
    Falls back to a real copy if hardlinking isn't possible (e.g. the source
    and destination are on different filesystems)."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_coco_dataset_into_train_validation(
    source_images_path: Path,
    source_annotations_path: Path,
    train_dataset_path: Path,
    val_dataset_path: Path,
    get_split_for_image: Callable[[str], bool],
) -> None:
    """
    Splits a COCO dataset into training and validation sets based on a provided function.

    Args:
        source_images_path: Path to the source images
        source_annotations_path: Path to the source annotations
        train_dataset_path: Path to the training dataset
        val_dataset_path: Path to the validation dataset
        get_split_for_image: Function that accepts image filename and returns True for training set images
    """
    # Assert all paths are valid
    if not source_images_path.exists():
        raise FileNotFoundError(f"Images folder not found at {source_images_path}")
    if not source_annotations_path.exists():
        raise FileNotFoundError(
            f"COCO annotations file not found at {source_annotations_path}"
        )
    if not train_dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found at {train_dataset_path}")
    if not val_dataset_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at {val_dataset_path}")

    # Create output directories
    train_images_path = train_dataset_path / settings.images_folder_name
    val_images_path = val_dataset_path / settings.images_folder_name

    train_images_path.mkdir(parents=True)
    val_images_path.mkdir(parents=True)

    # Load COCO annotations
    with open(source_annotations_path, "r") as f:
        coco_data = json.load(f)

    # Initialize new COCO datasets
    train_coco = {
        "images": [],
        "annotations": [],
        "categories": Settings.coco_categories,
    }

    val_coco = {"images": [], "annotations": [], "categories": Settings.coco_categories}

    # Keep track of image IDs in each split
    train_image_ids = set()
    val_image_ids = set()

    # Split images based on the provided function
    for i, image in enumerate(coco_data.get("images", [])):
        # Get the image filename
        filename = image.get("file_name")

        # Use the provided function to determine if this is a training image
        is_train = get_split_for_image(filename)

        # Determine target paths
        if is_train:
            target_coco = train_coco
            target_image_ids = train_image_ids
            target_images_path = train_images_path
        else:
            target_coco = val_coco
            target_image_ids = val_image_ids
            target_images_path = val_images_path

        # Copy the image file to the target directory
        source_image_path = source_images_path / Path(filename).name
        target_image_path = target_images_path / Path(filename).name

        if not source_image_path.exists():
            print(f"Source image not found: {source_image_path}")
            continue

        # Add image to the appropriate split
        target_image_ids.add(image["id"])
        target_coco["images"].append(image)

        # only link if the target image does not exist
        if not target_image_path.exists():
            print(f"Linking image {i} of {len(coco_data.get('images', []))}", end="\r")
            _link_or_copy(source_image_path, target_image_path)

    print()

    # Split annotations based on image IDs
    for annotation in coco_data.get("annotations", []):
        # Ensure all annotations have already been filtered to only include the fish category
        assert (
            annotation["category_id"] == Settings.coco_category_id
        ), f"Annotation category_id is {annotation['category_id']} not {Settings.coco_category_id}"

        image_id = annotation["image_id"]

        if image_id in train_image_ids:
            train_coco["annotations"].append(annotation)
        elif image_id in val_image_ids:
            val_coco["annotations"].append(annotation)

    # Save the COCO annotations to files
    with open(train_dataset_path / settings.coco_file_name, "w") as f:
        json.dump(train_coco, f, indent=2)

    with open(val_dataset_path / settings.coco_file_name, "w") as f:
        json.dump(val_coco, f, indent=2)

    # Print summary
    print(f"Split dataset into:")
    print(
        f"  - Training: {len(train_coco['images'])} images, {len(train_coco['annotations'])} annotations"
    )
    print(
        f"  - Validation: {len(val_coco['images'])} images, {len(val_coco['annotations'])} annotations"
    )


def get_train_images_by_contiguous_blocks(
    images_path: Path, block_size: int = 500, hold_out_every: int = 5, offset: int = 2
) -> list[str]:
    """Train filenames for a dataset that is one continuous recording.

    Some sources ship a single unbroken sequence of frames with no camera,
    deployment or video id to group on -- kakadu (kakadu_0.jpg ... kakadu_44111),
    fjordfish and project_natick are all like this. Splitting those frames at
    random is the worst thing you can do: neighbouring frames are near-identical,
    so ~95% of val frames end up sitting directly between two train frames and
    val stops measuring generalization at all.

    Instead, order the frames by their trailing number, cut them into blocks, and
    hold out every Nth block whole. Only the two frames at each block boundary
    are adjacent across the split, so leakage drops from ~95% to ~1%, while
    holding out blocks spread through the recording (rather than one contiguous
    tail) keeps val representative of the whole sequence.

    Defaults hold out one block in five, i.e. the configured 20% val ratio.
    """
    all_images = [
        image
        for image in images_path.glob("*")
        if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    ]

    def order(image: Path):
        numbers = re.findall(r"\d+", image.stem)
        # trailing number is the frame counter; the name itself breaks ties so
        # the order never depends on the filesystem's listing order
        return (int(numbers[-1]) if numbers else 0, image.name)

    all_images.sort(key=order)
    return [
        image.name
        for index, image in enumerate(all_images)
        if (index // block_size) % hold_out_every != offset
    ]


def get_train_images_with_random_splitting(images_path: Path) -> list[str]:
    """
    Randomly split images into train/val sets using the configured ratio.
    Returns list of image filenames that should be in the train set.

    NOTE: only correct for datasets of independent stills. If the images are
    frames of a continuous recording, use get_train_images_by_contiguous_blocks
    instead -- see the leakage discussion there.
    """
    all_images = list(images_path.glob("*"))
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    all_images = [img for img in all_images if img.suffix.lower() in image_extensions]

    train_ratio = 1 - settings.train_val_split_ratio
    train_size = int(len(all_images) * train_ratio)
    random.seed(settings.random_state)
    train_images = random.sample(all_images, train_size)
    return [image.name for image in train_images]
