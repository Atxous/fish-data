# same idea as inspect_samples.py but only for the newer datasets, and it knows how
# to dig the images out of the raw trees for the ones that never got copied over
# usage: python inspect_new_datasets.py --datasets jedi kakadu --n 15

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # no display on the cluster
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

PROCESSING_DIR = Path("./data/processing")
RAW_DIR = Path("./data/raw")
OUT_ROOT = Path("./inspection")

# only these, anything else gets skipped with a warning
DATASETS = [
    "deepfish", "fathomnet", "jedi", "kakadu", "mft25",
    "mit_river_herring", "nmarine", "noaa_fitw", "obsea",
    "pomerfish", "project_natick", "torsi",
]

# these ones never had their images copied into processing, so go look under
# data/raw/<dataset>/<subroot> instead
RAW_IMAGE_SUBROOTS = {
    "deepfish":  ["DeepFish"],
    "fathomnet": ["images"],
    "jedi":      ["JediOrganismDetectionDataset"],
    "pomerfish": ["PomerFish"],
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# in preference order, the most processed json first
CANDIDATE_FILENAMES = [
    "annotations_coco_compressed.json",
    "compressed_annotations.json",
    "annotations_coco_1_indexed.json",
    "annotations_coco.json",
]


def find_coco_file(dataset_dir: Path):
    for name in CANDIDATE_FILENAMES:
        p = dataset_dir / name
        if p.exists():
            return p
    # nothing we know by name, so go fishing
    for pattern in ("*compressed*.json", "*coco*.json", "*.json"):
        matches = sorted(dataset_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


# now the annoying part, matching a file_name in the json to an actual file on disk

def _strip_prefix(name: str, dataset: str) -> str:
    base = Path(name).name
    if base.startswith(f"{dataset}_"):
        base = base[len(dataset) + 1:]
    return base


_raw_index_cache = {}


# index every image under the raw subroots, keyed by relative path and by basename,
# all lowercased. cached per dataset bc an rglob over these nested trees for every
# single image we want to draw is unbelievably slow
def build_raw_index(dataset: str):
    if dataset in _raw_index_cache:
        return _raw_index_cache[dataset]

    by_relpath, by_basename = {}, {}
    for sub in RAW_IMAGE_SUBROOTS.get(dataset, []):
        root = RAW_DIR / dataset / sub
        if not root.exists():
            print(f"  [warn] raw image root not found: {root}")
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                by_relpath[p.relative_to(root).as_posix().lower()] = p
                by_basename.setdefault(p.name.lower(), []).append(p)

    _raw_index_cache[dataset] = (by_relpath, by_basename)
    if not by_basename:
        print(f"  [warn] no raw images indexed for {dataset}")
    return _raw_index_cache[dataset]


def find_image_path_raw(dataset: str, file_name: str):
    by_relpath, by_basename = build_raw_index(dataset)
    fn = file_name.replace("\\", "/")
    base = Path(fn).name

    # 1) try the relative path first, some file_names carry a split subdir along
    #    with them like jedi's coco_train_data/foo.jpg
    if fn.lower() in by_relpath:
        return by_relpath[fn.lower()]

    # 2) then the basename, then the basename with the dataset prefix taken back off.
    #    processing renames files to "<dataset>_<orig>" but raw still has <orig>
    for b in (base.lower(), _strip_prefix(file_name, dataset).lower()):
        hits = by_basename.get(b)
        if not hits:
            continue
        if len(hits) == 1:
            return hits[0]
        # same basename living in a few different subfolders, take a full path match
        # if there is one
        for h in hits:
            if h.as_posix().lower().endswith(fn.lower()):
                return h
        print(f"    [ambiguous] {file_name}: {len(hits)} matches, going with {hits[0]}")
        return hits[0]
    return None


def find_image_path_processing(dataset_dir: Path, file_name: str):
    dataset_name = dataset_dir.name
    raw_dir = RAW_DIR / dataset_name

    # the same name shows up with and without the dataset prefix depending on how
    # far through processing the dataset got, so try it every way
    base = Path(file_name).name
    prefixed = f"{dataset_name}_{base}"
    stripped = base
    if base.startswith(f"{dataset_name}_"):
        stripped = base[len(dataset_name) + 1:]
    candidates = [file_name, base, prefixed, stripped]

    search_dirs = [
        dataset_dir / "JPEGImages",
        dataset_dir / "images",
        dataset_dir,
        raw_dir / "JPEGImages",
        raw_dir / "images",
        raw_dir,
    ]
    for d in search_dirs:
        for fn in candidates:
            p = d / fn
            if p.exists():
                return p

    # last resort, walk the whole tree looking for the basename
    for root in (dataset_dir, raw_dir):
        if root.exists():
            matches = list(root.rglob(base))
            if matches:
                return matches[0]
    return None


def find_image_path(dataset: str, dataset_dir: Path, file_name: str):
    if dataset in RAW_IMAGE_SUBROOTS:
        return find_image_path_raw(dataset, file_name)
    return find_image_path_processing(dataset_dir, file_name)


def draw(image_path: Path, boxes, out_path: Path, title: str):
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"    cannot open {image_path}: {e}")
        return False

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(img)
    for (x, y, w, h) in boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.5,
                                       edgecolor="lime", facecolor="none"))
    ax.set_title(f"{title}  ({len(boxes)} boxes)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


def process_dataset(name: str, dataset_dir: Path, n: int, n_empty: int, rng):
    coco_path = find_coco_file(dataset_dir)
    if coco_path is None:
        print(f"[skip] {name}: no COCO json in {dataset_dir}")
        return

    with open(coco_path) as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    if not images:
        print(f"[skip] {name}: no images in {coco_path.name}")
        return

    boxes_by_img = {}
    for a in annotations:
        bbox = a.get("bbox")
        if bbox and len(bbox) >= 4:
            boxes_by_img.setdefault(a["image_id"], []).append(bbox[:4])

    # draw a few of the empty ones too, that's where the label problems hide
    img_by_id = {img["id"]: img for img in images}
    annotated_ids = [i for i in boxes_by_img if i in img_by_id]
    empty_ids = [img["id"] for img in images if img["id"] not in boxes_by_img]

    rng.shuffle(annotated_ids)
    rng.shuffle(empty_ids)
    pick_annotated = annotated_ids[:n]
    pick_empty = empty_ids[:n_empty]

    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    src = "raw" if name in RAW_IMAGE_SUBROOTS else "processing"
    print(f"[{name}] {len(annotated_ids)} annotated imgs, {len(empty_ids)} empty, "
          f"drawing {len(pick_annotated)} annotated + {len(pick_empty)} empty "
          f"(images from {src})")

    saved = 0
    for idx, img_id in enumerate(pick_annotated):
        img = img_by_id[img_id]
        ip = find_image_path(name, dataset_dir, img["file_name"])
        if ip is None:
            print(f"    missing image file: {img['file_name']}")
            continue
        out = out_dir / f"annotated_{idx:02d}_{Path(img['file_name']).stem}.png"
        if draw(ip, boxes_by_img[img_id], out, name):
            saved += 1

    for idx, img_id in enumerate(pick_empty):
        img = img_by_id[img_id]
        ip = find_image_path(name, dataset_dir, img["file_name"])
        if ip is None:
            print(f"    missing image file: {img['file_name']}")
            continue
        out = out_dir / f"EMPTY_{idx:02d}_{Path(img['file_name']).stem}.png"
        draw(ip, [], out, f"{name} [labeled empty]")

    print(f"    saved {saved} annotated samples to {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15,
                    help="how many images to draw per dataset")
    ap.add_argument("--n-empty", type=int, default=3,
                    help="how many zero-box images to draw on top of that")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="just some of the datasets above, default is all of them")
    args = ap.parse_args()

    if not PROCESSING_DIR.exists():
        print(f"no {PROCESSING_DIR}, process the datasets first")
        return

    rng = random.Random(args.seed)

    targets = args.datasets or DATASETS
    unknown = [d for d in targets if d not in DATASETS]
    if unknown:
        print(f"[warn] not one of the datasets up top, skipping: {unknown}")
    targets = [d for d in targets if d in DATASETS]

    for name in targets:
        dataset_dir = PROCESSING_DIR / name
        if not dataset_dir.is_dir():
            print(f"[skip] {name}: no processing dir at {dataset_dir}")
            continue
        process_dataset(name, dataset_dir, args.n, args.n_empty, rng)

    print("Done")


if __name__ == "__main__":
    main()
