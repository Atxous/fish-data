"""
VIAME FishTrack Dataset
Source: https://viame.kitware.com/
Split logic: Pre-split by URL (train and val downloaded separately)
Categories kept: All fish (non_fish categories excluded at download time)

Converts VIAME CSV annotations to COCO format. Extracts frames from videos.
No split function needed as train/val are separate downloads.
"""

import json
import random
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import pandas as pd
import supervision as sv

from datasets.settings import Settings
from datasets.utils import download_and_extract


DATASET_SHORTNAME = "viame_fishtrack"
TESTING = False
all_species = set()

settings = Settings()


def _is_non_fish(species: str) -> bool:
    return species.startswith("non_fish")


def build_image_id(video_path: Path, frame_id: str) -> str:
    """Generate a unique identifier for a video frame."""
    return f"{video_path.stem}_{frame_id}"


def timestamp_to_milliseconds(timestamp_str: str) -> int:
    """Convert a timestamp string in format HH:MM:SS.ffffff to milliseconds."""
    hours, minutes, seconds = timestamp_str.split(":")
    seconds, microseconds = seconds.split(".")

    hours = int(hours)
    minutes = int(minutes)
    seconds = int(seconds)
    microseconds = int(microseconds.ljust(6, "0"))

    total_milliseconds = (
        hours * 3600 * 1000
        + minutes * 60 * 1000
        + seconds * 1000
        + microseconds // 1000
    )
    return total_milliseconds


def _timestamp_to_frame_index(timestamp_str: str, fps: float) -> int:
    """Map an HH:MM:SS.ffffff timestamp to a 0-based frame index."""
    return int(round(timestamp_to_milliseconds(timestamp_str) / 1000.0 * fps))


def _row_bbox(row: pd.Series):
    """Return [xmin, ymin, width, height] from a VIAME annotation row."""
    xmin = float(row["4-7: Img-bbox(TL_x"])
    ymin = float(row["TL_y"])
    xmax = float(row["BR_x"])
    ymax = float(row["BR_y)"])
    return [xmin, ymin, xmax - xmin, ymax - ymin]


def extract_video_frames_sequential(
    cap: "cv2.VideoCapture", needed: dict, frames_path: Path
) -> dict:
    """Extract many frames in a SINGLE linear decode pass.

    needed maps {frame_index: set(frame_id, ...)}. We grab() cheaply through
    the stream and only retrieve()/decode at target indices, instead of seeking
    (cap.set(POS_MSEC)) once per frame — which re-decodes from a keyframe every
    time. With ~5.8k target frames in a camera, per-frame seeking took ~20 min
    (and stalled); one linear pass is far faster.

    Returns {frame_id: (filename, height, width)} for frames obtained."""
    frames_path.mkdir(parents=True, exist_ok=True)
    result = {}
    if not needed:
        return result

    max_idx = max(needed)
    pos = 0
    while pos <= max_idx:
        if not cap.grab():
            break
        fids = needed.get(pos)
        if fids:
            ok, frame = cap.retrieve()
            if ok:
                height, width, _ = frame.shape
                for fid in fids:
                    filename = f"{fid}.jpg"
                    out = frames_path / filename
                    if not out.exists():
                        cv2.imwrite(str(out), frame)
                    result[fid] = (filename, height, width)
        pos += 1
    return result


def get_frame_from_images(
    row: pd.Series,
    camera_path: Path,
    output_frames_path: Path,
    coco_data: dict,
    image_ids: set,
):
    """Extract frame from images and add to COCO dataset."""
    annotation_frame_id = row["2: Video or Image Identifier"]
    frame_id = build_image_id(camera_path, annotation_frame_id)

    if frame_id not in image_ids:
        frame_path = camera_path / annotation_frame_id
        assert frame_path.exists(), f"Frame not found: {frame_path}"

        height, width, _ = cv2.imread(str(frame_path)).shape

        image_ids.add(frame_id)
        new_frame_path = output_frames_path / frame_id
        shutil.copy(frame_path, new_frame_path)

        coco_data["images"].append(
            {
                "id": frame_id,
                # basename only -- COCO file_name is resolved against the images
                # directory, so a full path here doubles the prefix and makes the
                # image unloadable. This branch (image-sequence sources such as
                # IFREMER-DropCam and PIFSC-MOUSS) stranded 1262 val images and
                # the 4209 annotations on them; the video branch below was fine.
                "file_name": frame_id,
                "height": height,
                "width": width,
            }
        )
    return frame_id


def viame_to_coco(camera_path: Path, images_dir: Path, coco_data: dict):
    """Converts VIAME annotations to COCO format."""
    global all_species

    csv_path = camera_path / "annotations.viame.csv"
    assert csv_path.exists(), f"CSV file not found: {csv_path}"

    is_video = True
    video_path = camera_path / f"{camera_path.name}.mp4"
    if not video_path.exists():
        print(f"Video file not found: {video_path}, trying to use png images instead")
        images_available = len(list(camera_path.glob("*.png")))
        assert images_available > 0, f"No png images found in {camera_path}"
        is_video = False
        print(f"Using {images_available} png images instead of video")

    df = pd.read_csv(csv_path, skiprows=lambda x: x in [1])

    output_frames_path = images_dir
    output_frames_path.mkdir(parents=True, exist_ok=True)

    def _row_species_ok(row):
        species = row["10-11+: Repeated Species"]
        if species not in all_species:
            all_species.add(species)
            print(f"Processing species: {species}")
        return pd.notna(species) and not _is_non_fish(species)

    if is_video:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open video {video_path}; skipping camera.")
            return
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97

            # Pass 1: collect the frames we need and the annotations, without
            # touching the video decoder yet.
            needed = {}           # frame_index -> set(frame_id)
            pending = []          # (frame_id, bbox)
            for index, row in df.iterrows():
                if TESTING and index > 100:
                    break
                if not _row_species_ok(row):
                    continue
                ts = row["2: Video or Image Identifier"]
                frame_id = build_image_id(video_path, ts)
                try:
                    bbox = _row_bbox(row)
                except Exception as e:
                    print(f"Error parsing bbox on row {index}: {e}")
                    continue
                needed.setdefault(_timestamp_to_frame_index(ts, fps), set()).add(frame_id)
                pending.append((frame_id, bbox))

            # Pass 2: one linear decode pass over the video.
            dims = extract_video_frames_sequential(cap, needed, output_frames_path)
        finally:
            cap.release()

        # Pass 3: emit COCO images/annotations for frames actually obtained.
        for fid, (filename, h, w) in dims.items():
            coco_data["images"].append(
                {"id": fid, "file_name": str(filename), "height": h, "width": w}
            )
        annotation_id = len(coco_data["annotations"]) + 1
        for frame_id, bbox in pending:
            if frame_id not in dims:
                continue
            coco_data["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": frame_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
        return

    # image (png) camera: extract per row (no video seeking involved)
    image_ids = set()
    annotation_id = len(coco_data["annotations"]) + 1
    for index, row in df.iterrows():
        if TESTING and index > 100:
            break
        if not _row_species_ok(row):
            continue
        try:
            frame_id = get_frame_from_images(
                row, camera_path, output_frames_path, coco_data, image_ids
            )
            bbox = _row_bbox(row)
        except Exception as e:
            print(f"Error processing row {index}: {e}")
            continue
        coco_data["annotations"].append(
            {
                "id": annotation_id,
                "image_id": frame_id,
                "category_id": 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }
        )
        annotation_id += 1


def download_data_and_build_coco_dataset(
    raw_data_download_path: Path, coco_dataset_path: Path, data_url: str
) -> Tuple[Path, Path]:
    """Downloads VIAME dataset and builds a COCO dataset.

    Each camera is checkpointed to _camera_checkpoints/<name>.json after it is
    processed, so a re-run (this dataset is large and frame extraction is slow)
    resumes from where it left off instead of re-extracting every video."""
    downloaded_data_path = download_and_extract(
        raw_data_download_path, data_url, DATASET_SHORTNAME
    )

    fish_category = {"id": 1, "name": "fish"}
    coco_data = {"images": [], "annotations": [], "categories": [fish_category]}

    images_output_path = coco_dataset_path / "JPEGImages"
    images_output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = coco_dataset_path / "_camera_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for camera_path in sorted(downloaded_data_path.glob("*")):
        if not camera_path.is_dir():
            continue
        checkpoint = checkpoint_dir / f"{camera_path.name}.json"
        if checkpoint.exists():
            with open(checkpoint) as f:
                cam = json.load(f)
            print(f"Resuming camera {camera_path.name} from checkpoint "
                  f"({len(cam['images'])} images)")
        else:
            print(f"Processing camera: {camera_path}...")
            cam = {"images": [], "annotations": []}
            viame_to_coco(camera_path, images_output_path, cam)
            with open(checkpoint, "w") as f:
                json.dump(cam, f)
        coco_data["images"].extend(cam["images"])
        coco_data["annotations"].extend(cam["annotations"])
        print(f"Images loaded in coco dataset: {len(coco_data['images'])}")

    # Annotation ids restart at 1 in each camera; renumber to be globally unique.
    for new_id, ann in enumerate(coco_data["annotations"], start=1):
        ann["id"] = new_id

    annotations_path = coco_dataset_path / "annotations_coco.json"
    with open(annotations_path, "w") as f:
        json.dump(coco_data, f)

    return images_output_path, annotations_path


def setup_raw_processed_directories_for_dataset(dataset_name: str) -> tuple[Path, Path]:
    raw_data_path = settings.raw_dir / dataset_name
    processed_data_path = settings.processed_dir / dataset_name
    return raw_data_path, processed_data_path


def main():
    """
    Downloads the VIAME FishTrack data.
    No need to split in train and val, as the VIAME FishTrack data is already split.
    No need to compress the annotations into fish only, as the
    download_data_and_build_coco_dataset function already does this.
    """
    # Download the train data
    train_data_name = f"{DATASET_SHORTNAME}{settings.train_dataset_suffix}"
    train_raw_data_path, train_coco_dataset_path = (
        setup_raw_processed_directories_for_dataset(train_data_name)
    )
    train_raw_data_path.mkdir(parents=True, exist_ok=True)
    train_coco_dataset_path.mkdir(parents=True, exist_ok=True)

    train_data_url = "https://viame.kitware.com/api/v1/dive_dataset/export?folderIds=[%2265a19f85cf5a99794ea9ccfb%22,%2265a1a15fcf5a99794eaaa790%22,%2265a1a028cf5a99794eaa2419%22,%2265a19f70cf5a99794ea9c1f7%22,%2265a19f59cf5a99794ea9b5b4%22,%2265a19f70cf5a99794ea9c20c%22,%2265a1a160cf5a99794eaaa7e7%22,%2265a1a123cf5a99794eaa925a%22,%2265a19f85cf5a99794ea9cd00%22,%2265a1a040cf5a99794eaa3185%22,%2265a19f9bcf5a99794ea9d8e3%22,%2265a1a13acf5a99794eaa9c17%22,%2265a1a16dcf5a99794eaaabd2%22,%2265a1a160cf5a99794eaaa7db%22,%2265a1a162cf5a99794eaaa858%22,%2265a1a11bcf5a99794eaa8dbb%22,%2265a19f83cf5a99794ea9cc04%22,%2265a19fcecf5a99794ea9f433%22,%2265a1a144cf5a99794eaa9f0c%22,%2265a1a0dccf5a99794eaa7ac8%22]"
    download_data_and_build_coco_dataset(
        raw_data_download_path=train_raw_data_path,
        coco_dataset_path=train_coco_dataset_path,
        data_url=train_data_url,
    )

    # Download the val data
    val_data_name = f"{DATASET_SHORTNAME}{settings.val_dataset_suffix}"
    val_raw_data_path, val_coco_dataset_path = (
        setup_raw_processed_directories_for_dataset(val_data_name)
    )
    val_raw_data_path.mkdir(parents=True, exist_ok=True)
    val_coco_dataset_path.mkdir(parents=True, exist_ok=True)

    val_data_url = "https://viame.kitware.com/api/v1/dive_dataset/export?folderIds=[%2265a1a1d1cf5a99794eaacb57%22,%2265a1a291cf5a99794eab01fb%22,%2265a1a205cf5a99794eaadbb6%22,%2265a1a223cf5a99794eaae509%22,%2265a1a20ccf5a99794eaadddd%22,%2265a1a1d1cf5a99794eaacb3d%22,%2265a1a23ecf5a99794eaaed79%22,%2265a1a20ccf5a99794eaadde0%22,%2265a1a223cf5a99794eaae50e%22,%2265a1a1d1cf5a99794eaacb52%22,%2265a1a28fcf5a99794eab01b2%22,%2265a1a22fcf5a99794eaae8c1%22,%2265a1a205cf5a99794eaadbbb%22,%2265a1a1ffcf5a99794eaad9c8%22,%2265a1a1d8cf5a99794eaacd93%22,%2265a1a1f1cf5a99794eaad548%22,%2265a1a1d1cf5a99794eaacb67%22,%2265a1a23ecf5a99794eaaed82%22,%2265a1a230cf5a99794eaae92a%22,%2265a1a244cf5a99794eaaef6b%22]"
    download_data_and_build_coco_dataset(
        raw_data_download_path=val_raw_data_path,
        coco_dataset_path=val_coco_dataset_path,
        data_url=val_data_url,
    )


if __name__ == "__main__":
    main()
