"""
FISHTRAC (fish-detrac) Dataset
Source: https://github.com/tmandel/fish-detrac
Paper:  Mandel et al., "Detection Confidence Driven Multi-Object Tracking to
        Recover Reliable Tracks From Unreliable Detections", Pattern Recognition 2023.

Real-world underwater fish MOT video off Hawai'i island (mostly diver-collected,
near coral reefs). 14 videos / ~3,449 fully annotated frames / ~131 individual
fish. Distributed in UA-DETRAC format: per-video frame folders (DETRAC-images)
plus per-video MATLAB ground-truth files (DETRAC-Train-Annotations-MAT).

NOTE ON SPLITS: only the TRAIN split (3 videos) is currently downloadable; the
11-video test set link is still "coming soon" on the repo. This script ingests
whatever DETRAC sequences it finds, so it will pick up the test set too once you
drop it in raw/.

Categories kept: All (every annotation is a fish) -> compressed to single 'fish'.
"""

import os
import json
import shutil
import random
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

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

DATASET_SHORTNAME = "fishtrac"
CATEGORIES_FILTER = None  # all annotations are fish

# Only the train split is currently published; add more entries here if/when the
# test set is released (same DETRAC layout).
FISHTRAC_ARCHIVES = {
    "fishtrac-train.zip": "https://web.datadrivengame.science/fishtrac/fishtrac-train.zip",
    # "fishtrac-test.zip": "https://web.datadrivengame.science/fishtrac/fishtrac-test.zip",  # not live yet
}

IMAGES_DIRNAME = "DETRAC-images"
ANNOTATIONS_DIRNAME = "DETRAC-Train-Annotations-MAT"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# DETRAC gtInfo stores X/Y/W/H as [num_frames x num_targets] matrices, 0 = absent.
# The (X, Y) origin convention varies between DETRAC-derived exports. This one is
# center-bottom, verified two ways: rendering both conventions shows top_left
# putting every box on bare coral below-right of the fish while center_bottom
# wraps it, and the trained detector's predictions sat a median (11.1, 10.9) px
# up-and-left of the top_left boxes in a 640px frame -- i.e. exactly the
# (w/2, h) shift between the two conventions. Left as top_left this dataset
# scored F1 0.02 because essentially no box overlapped its fish.
DETRAC_BBOX_ORIGIN = "center_bottom"  # or "top_left"

settings = Settings()

processing_dir = settings.intermediate_dir / DATASET_SHORTNAME
coco_images_path = processing_dir / settings.images_folder_name
coco_annotations_path = processing_dir / settings.coco_file_name
coco_annotations_1_indexed = processing_dir / "fishtrac_1_indexed_annotations.json"
compressed_annotations_path = processing_dir / "annotations_coco_compressed.json"


def _resolve_detrac_dirs(raw_path: Path):
    """Find DETRAC-images/ and DETRAC-Train-Annotations-MAT/, tolerating one
    nested top-level folder (zips sometimes extract into a subdir)."""
    candidates = [raw_path] + [p for p in raw_path.iterdir() if p.is_dir()]
    for base in candidates:
        images = base / IMAGES_DIRNAME
        annots = base / ANNOTATIONS_DIRNAME
        if images.exists() and annots.exists():
            return images, annots
    raise FileNotFoundError(
        f"Could not locate {IMAGES_DIRNAME}/ and {ANNOTATIONS_DIRNAME}/ under "
        f"{raw_path}. Check how fishtrac-train.zip extracted."
    )


def download_data(download_path: Path):
    download_path.mkdir(parents=True, exist_ok=True)
    try:
        _resolve_detrac_dirs(download_path)
        print("DETRAC data already present in raw/, skipping download.")
        return
    except FileNotFoundError:
        pass

    for name, url in FISHTRAC_ARCHIVES.items():
        archive_path = download_path / name
        if not archive_path.exists():
            print(f"Downloading {name} ...")
            download_file(url, archive_path)
        print(f"Extracting {name} ...")
        extract_downloaded_file(archive_path, download_path, CompressionType.ZIP)


# ---------------------------------------------------------------------------
# DETRAC MAT ground-truth parsing
# ---------------------------------------------------------------------------

def _get_field(struct, name):
    """Read a field from a scipy mat_struct (attr) or a dict."""
    if hasattr(struct, name):
        return getattr(struct, name)
    if isinstance(struct, dict) and name in struct:
        return struct[name]
    return None


def _find_gtinfo(mat: dict):
    """Locate the ground-truth struct holding X/Y/W/H. Prefer 'gtInfo'."""
    if "gtInfo" in mat:
        return mat["gtInfo"]
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        if all(_get_field(v, f) is not None for f in ("X", "Y", "W", "H")):
            return v
    raise KeyError("No gtInfo-like struct with X/Y/W/H found in MAT file.")


def _as_2d(arr):
    a = np.atleast_1d(np.asarray(arr, dtype=float))
    if a.ndim == 1:  # single target -> column
        a = a[:, None]
    return a


def parse_detrac_mat(mat_path: Path):
    """Return a list of per-frame box lists: boxes_by_frame[f] = [(x,y,w,h), ...]
    in top-left COCO convention. Frame index f is 0-based and aligns with the
    sorted image list of the sequence."""
    mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    gt = _find_gtinfo(mat)
    X, Y = _as_2d(_get_field(gt, "X")), _as_2d(_get_field(gt, "Y"))
    W, H = _as_2d(_get_field(gt, "W")), _as_2d(_get_field(gt, "H"))

    n_frames = min(X.shape[0], Y.shape[0], W.shape[0], H.shape[0])
    boxes_by_frame = []
    for f in range(n_frames):
        row = []
        for t in range(X.shape[1]):
            w, h = W[f, t], H[f, t]
            if w <= 0 or h <= 0:  # 0 = target absent in this frame
                continue
            x, y = X[f, t], Y[f, t]
            if DETRAC_BBOX_ORIGIN == "center_bottom":
                x, y = x - w / 2.0, y - h
            row.append((float(x), float(y), float(w), float(h)))
        boxes_by_frame.append(row)
    return boxes_by_frame


def _sequence_images(seq_dir: Path):
    return sorted(p for p in seq_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def convert_detrac_to_coco(raw_path: Path):
    if coco_annotations_path.exists():
        print(f"COCO dataset already exists: {coco_annotations_path}")
        return

    images_root, annots_root = _resolve_detrac_dirs(raw_path)
    coco_images_path.mkdir(parents=True, exist_ok=True)

    images, annotations = [], []
    img_id, ann_id = 0, 0

    seq_dirs = sorted(d for d in images_root.iterdir() if d.is_dir())
    for seq_dir in seq_dirs:
        seq = seq_dir.name
        mat_path = annots_root / f"{seq}.mat"
        if not mat_path.exists():
            # some exports suffix the mat, e.g. <seq>_v3.mat
            alt = sorted(annots_root.glob(f"{seq}*.mat"))
            if not alt:
                print(f"  [skip] {seq}: no MAT annotation")
                continue
            mat_path = alt[0]

        frame_imgs = _sequence_images(seq_dir)
        boxes_by_frame = parse_detrac_mat(mat_path)
        if len(boxes_by_frame) != len(frame_imgs):
            print(f"  [warn] {seq}: {len(boxes_by_frame)} annotated frames vs "
                  f"{len(frame_imgs)} images; using min")
        n = min(len(boxes_by_frame), len(frame_imgs))

        n_boxes = 0
        for f in range(n):
            src = frame_imgs[f]
            # disambiguate across sequences; '__' separates seq from frame so the
            # later video-based split can recover the sequence name.
            dst_name = f"{seq}__{src.name}"
            dst = coco_images_path / dst_name
            if not dst.exists():
                shutil.copy2(src, dst)
            with Image.open(dst) as im:
                width, height = im.size

            images.append({"id": img_id, "file_name": dst_name,
                           "width": width, "height": height})
            for (x, y, w, h) in boxes_by_frame[f]:
                # clamp to image bounds
                x = max(0.0, min(x, width))
                y = max(0.0, min(y, height))
                w = max(0.0, min(w, width - x))
                h = max(0.0, min(h, height - y))
                if w <= 0 or h <= 0:
                    continue
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": 0,
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                })
                ann_id += 1
                n_boxes += 1
            img_id += 1
        print(f"  [{seq}] {n} frames, {n_boxes} boxes")

    if not images:
        raise RuntimeError("No DETRAC frames converted; check images/MAT layout.")

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 0, "name": "fish"}],
    }
    with open(coco_annotations_path, "w") as fh:
        json.dump(coco, fh)
    print(f"Wrote {len(images)} images / {len(annotations)} boxes -> {coco_annotations_path}")


def get_train_images_by_video(image_folder: Path) -> list[str]:
    """Split by source video so frames from one clip don't straddle train/val.
    Processing filenames look like '<prefix>_<seq>__<frame>.jpg'; the video key
    is everything before '__'."""
    all_images = [p for p in image_folder.glob("*") if p.suffix.lower() in IMAGE_EXTS]
    videos = {}
    for img in all_images:
        video_key = img.name.split("__")[0] or img.stem
        videos.setdefault(video_key, []).append(img.name)

    video_keys = sorted(videos)
    random.seed(settings.random_state)
    random.shuffle(video_keys)
    train_ratio = 1 - settings.train_val_split_ratio
    n_train = max(1, int(round(len(video_keys) * train_ratio)))
    train_videos = set(video_keys[:n_train])

    train_images = []
    for k in train_videos:
        train_images.extend(videos[k])
    return train_images


def main():
    raw_download_path = settings.raw_dir / DATASET_SHORTNAME
    download_data(raw_download_path)

    processing_dir.mkdir(parents=True, exist_ok=True)
    convert_detrac_to_coco(raw_download_path)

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

    # set(), not list: the predicate below is a membership test run once
    # per image, which is O(n^2) against a list (salmon is 1.39M images).
    train_image_names = set(get_train_images_by_video(coco_images_path))
    should_the_image_be_included_in_train_set = (
        lambda image_name: image_name in train_image_names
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
        coco_images_path,
        compressed_annotations_path,
        train_dataset_path,
        val_dataset_path,
        should_the_image_be_included_in_train_set,
    )


if __name__ == "__main__":
    main()
