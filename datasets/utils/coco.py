import json
from pathlib import Path
from typing import List, Optional

import cv2

from datasets.settings import Settings

# Two boxes on one image overlapping above this are treated as the same animal
# annotated twice, not two fish. See the dedupe block in
# compress_annotations_to_single_category.
DUPLICATE_BOX_IOU = 0.9


def mask_to_polygons(instance_mask):
    """Trace a binary instance mask's outer contour(s) into COCO polygon format
    ([[x1, y1, x2, y2, ...], ...]). Returns [] if the region is too small/thin
    to trace (e.g. a 1-2px connected component)."""
    contours, _ = cv2.findContours(instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [
        contour.flatten().astype(float).tolist()
        for contour in contours
        if len(contour) >= 3
    ]


def bbox_iou(first_bbox, second_bbox) -> float:
    """Intersection over union of two COCO [x, y, w, h] boxes."""
    ax, ay, aw, ah = (float(v) for v in first_bbox)
    bx, by, bw, bh = (float(v) for v in second_bbox)
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def compress_annotations_to_single_category(
    annotations_path: Path, categories_filter: Optional[List[str]], output_path: Path
):
    """
    Discards all annotations except for the ones in the categories_filter list.
    For the ones that are kept, it renames all categories to a single category, fish.

    NOTE: If categories_filter is None, all annotations are kept.
    """
    # Check if new annotation file already exists
    if output_path.exists():
        print(f"New annotation file already exists at {output_path}")
        return output_path

    # Load the annotations
    with open(annotations_path, "r") as f:
        coco_data = json.load(f)

    # Check existing categories
    all_category_names = {c["name"] for c in coco_data["categories"]}
    if categories_filter is None:
        print(f"Found categories {all_category_names} but keeping all")
    else:
        print(
            f"Found categories {all_category_names} but only keeping {categories_filter}"
        )

    # Look categories up by their actual id. Category ids are not guaranteed to
    # be contiguous or 1-indexed (e.g. project_natick ends up with ids {2, 3}),
    # so indexing categories[category_id - 1] is wrong for those datasets.
    category_by_id = {c["id"]: c for c in coco_data["categories"]}

    # Filter annotations to only include the ones in the categories_filter list
    new_annotations = []
    skipped_no_bbox = 0
    skipped_duplicate = 0
    seen_boxes = {}
    for annotation in coco_data["annotations"]:
        # Some datasets (e.g. noaa_puget) include image-level labels with no
        # bounding box. Those are useless for detection, so drop them instead
        # of crashing on the missing/empty "bbox" key.
        bbox = annotation.get("bbox")
        if not bbox or len(bbox) != 4:
            skipped_no_bbox += 1
            continue

        # Zero-area boxes are not detections (roboflow_fish ships two at
        # [363, 368, 0, 0]). They survive as NaN-producing targets otherwise.
        if float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
            skipped_no_bbox += 1
            continue

        # A few sources ship the same box twice on the same image: torsi's
        # 2019-07-14 batch was imported twice upstream (every box duplicated,
        # annotation ids offset by a constant 2802), and noaa_puget has 285
        # repeats. Identical boxes teach nothing and make any overlay look like
        # it has fewer boxes than its count claims, which reads as a rendering
        # bug.
        #
        # Matching on exact coordinates alone misses 361 further repeats whose
        # coordinates drifted by a pixel or two (obsea, mft25, mit_river_herring
        # and others), so boxes are also dropped when they overlap an already
        # kept box on the same image at IoU > 0.9. Two distinct fish essentially
        # never overlap that closely, so genuinely crowded scenes keep their
        # boxes -- the check only fires on re-annotations of one animal.
        image_id = annotation["image_id"]
        rounded_bbox = tuple(round(float(v), 4) for v in bbox)
        kept_for_image = seen_boxes.setdefault(image_id, [])
        if rounded_bbox in kept_for_image or any(
            bbox_iou(rounded_bbox, kept) > DUPLICATE_BOX_IOU for kept in kept_for_image
        ):
            skipped_duplicate += 1
            continue
        kept_for_image.append(rounded_bbox)

        annotation.setdefault("iscrowd", 0)
        if "area" not in annotation:
            x, y, w, h = bbox
            annotation["area"] = float(w) * float(h)

        annotation_category = category_by_id[annotation["category_id"]]

        if not categories_filter or annotation_category["name"] in categories_filter:
            annotation["category_id"] = Settings.coco_category_id
            new_annotations.append(annotation)

    # Print the number of annotations before and after compression
    original_annotation_count = len(coco_data["annotations"])
    compressed_annotation_count = len(new_annotations)
    print(f"Original annotation count: {original_annotation_count}")
    print(f"Compressed annotation count: {compressed_annotation_count}")
    if skipped_no_bbox:
        print(f"Skipped {skipped_no_bbox} annotations with no/invalid bbox")
    if skipped_duplicate:
        print(f"Skipped {skipped_duplicate} exact duplicate boxes")

    # Compress categories to a single category
    coco_data["categories"] = Settings.coco_categories
    coco_data["annotations"] = new_annotations

    # Store the new annotation file
    with open(output_path, "w") as f:
        json.dump(coco_data, f, indent=2)

    return output_path


def convert_coco_annotations_from_0_indexed_to_1_indexed(
    input_coco_annotations_path: Path, output_coco_annotations_path: Path
) -> dict:
    """
    The standard COCO categories should be 1-indexed but some datasets are 0-indexed.
    This function converts the category ids to 1-indexed.
    """
    if output_coco_annotations_path.exists():
        print(f"New annotation file already exists at {output_coco_annotations_path}")
        return output_coco_annotations_path

    with open(input_coco_annotations_path, "r") as f:
        coco_data = json.load(f)

    for annotation in coco_data["annotations"]:
        annotation["category_id"] += 1
    for category in coco_data["categories"]:
        category["id"] += 1

    with open(output_coco_annotations_path, "w") as f:
        json.dump(coco_data, f, indent=2)

    return output_coco_annotations_path
