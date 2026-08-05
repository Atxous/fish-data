# draws yolov detections over the val data, stills or videos, everything under --out
# usage: python predict_detections.py images --datasets deep_vision nmarine brackish_dataset
#        python predict_detections.py videos --datasets mit_river_herring --frames 200 --fps 10

# boxes are drawn in the model's own input space (the 640x640 frame the clip dataset
# feeds it), so no rescale back to source resolution can hide a coordinate bug.
# predictions red with their confidence, ground truth green

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from fish_infer import (DEFAULT_CHECKPOINT, DEFAULT_TRAIN_CONFIG, GT_COLOR_RGB, PRED_COLOR_RGB,
                        build_clip_dataset, draw_boxes, frame_to_bgr, legend, banner,
                        load_model, load_train_config)
from datasets.settings import Settings

SETTINGS = Settings()

# buckets keyed off what a clip's center frame holds. dataset wide stuff like murky
# or clear water comes from which datasets you point this at, not from here
CONDITIONS = ("negative", "crowded", "small", "typical")


# picking which clips to draw

def image_sizes(data_config, name, split):
    # {file name: (width, height)} out of the split's coco json, so we can judge box
    # size as a fraction of the source image
    path = data_config.root / f"{name}_{split}" / SETTINGS.coco_file_name
    with open(path) as f:
        coco = json.load(f)
    return {Path(im["file_name"]).name: (im.get("width"), im.get("height"))
            for im in coco["images"]}


def classify(boxes, size):
    # bucket one center frame by its ground truth. size is (w, h) of the source
    # image, without it we can only go by how many boxes there are
    if not len(boxes):
        return "negative"
    if len(boxes) >= 5:
        return "crowded"
    width, height = size or (None, None)
    if width and height:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        if float(areas.median()) / (width * height) < 0.004: # under 0.4% of the frame
            return "small"
    return "typical"


def bucket_clips(dataset, sizes):
    # group the clip indices a ClipDataset sampled by condition
    buckets = {c: [] for c in CONDITIONS}
    for i, (video_idx, frame_idx) in enumerate(dataset.index):
        file_name = dataset.videos[video_idx][frame_idx]
        boxes = dataset.boxes.get(file_name, torch.zeros((0, 4)))
        buckets[classify(boxes, sizes.get(file_name))].append(i)
    return buckets


# drawing

def render_frame(frame, pred, gt, title_lines, score_threshold, box_thickness=2):
    # one annotated frame, red predictions with their scores over green ground truth
    image = frame_to_bgr(frame)
    draw_boxes(image, gt, GT_COLOR_RGB, thickness=box_thickness)
    draw_boxes(image, pred["boxes"], PRED_COLOR_RGB, scores=pred["scores"],
               thickness=box_thickness)
    legend(image, score_threshold)
    return banner(image, title_lines)


@torch.no_grad()
def predict_clip_batch(model, clips, device, score_threshold):
    return model.predict(clips.to(device), score_threshold)


def contact_sheet(panels, captions, out_path, title, cols=None):
    # grid of already annotated frames dumped into one png
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not panels:
        return None
    cols = cols or min(4, len(panels))
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows))
    axes = [axes] if rows * cols == 1 else list(axes.flat)
    for ax in axes:
        ax.axis("off")
    for ax, panel, caption in zip(axes, panels, captions):
        ax.imshow(panel[:, :, ::-1])
        ax.set_title(caption, fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=95, bbox_inches="tight")
    plt.close(fig)
    return out_path


# images mode

def run_images(model, data_config, args, device, score_threshold):
    out_root = Path(args.out) / "images"
    sheet_root = Path(args.out) / "contact_sheets"
    manifest = []

    for name in args.datasets:
        dataset = build_clip_dataset(data_config, name, args.split, args.pool)
        if dataset is None or not len(dataset):
            print(f"[skip] {name}: no {args.split} split on disk")
            continue
        try:
            sizes = image_sizes(data_config, name, args.split)
        except FileNotFoundError:
            sizes = {}
        buckets = bucket_clips(dataset, sizes)
        print(f"[{name}] pool {len(dataset)} clips -> "
              + ", ".join(f"{k}:{len(v)}" for k, v in buckets.items()))

        # take the first few clips of each bucket
        chosen = []
        for condition in CONDITIONS:
            want = args.per_negative if condition == "negative" else args.per_condition
            chosen += [(condition, i) for i in buckets[condition][:want]]
        if not chosen:
            continue

        panels, captions = [], []
        for start in range(0, len(chosen), args.batch_size):
            chunk = chosen[start:start + args.batch_size]
            samples = [dataset[i] for _, i in chunk]
            clips = torch.stack([s["frames"] for s in samples])
            preds = predict_clip_batch(model, clips, device, score_threshold)
            center = clips.shape[1] // 2 # only the middle frame gets drawn
            for (condition, idx), sample, pred in zip(chunk, samples, preds):
                gt = sample["boxes"][center]
                frame_name = sample["frame_files"][center]
                p = pred[center]
                title = [f"{name}  [{condition}]  thr={score_threshold:g}",
                         f"{frame_name[:58]}",
                         f"pred {len(p['boxes'])}  gt {len(gt)}"]
                panel = render_frame(sample["frames"][center], p, gt, title, score_threshold)
                panels.append(panel)
                captions.append(f"{condition}: pred {len(p['boxes'])} / gt {len(gt)}")
                out_dir = out_root / name
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{condition}_{idx:04d}_{Path(frame_name).stem[:50]}.png"
                cv2.imwrite(str(out_path), panel)
                manifest.append({"dataset": name, "condition": condition,
                                 "frame": frame_name, "path": str(out_path),
                                 "n_pred": len(p["boxes"]), "n_gt": len(gt),
                                 "scores": [round(float(s), 3) for s in p["scores"]]})

        sheet = contact_sheet(
            panels, captions, sheet_root / f"{name}.png",
            f"{name} — YOLOV detections (red = pred + score, green = ground truth), "
            f"threshold {score_threshold:g}")
        if sheet:
            print(f"  wrote {sheet} and {len(panels)} per-image PNGs")

    return manifest


def cross_dataset_sheet(manifest, args, condition, out_path, per_dataset=1):
    # one sheet for a single condition, mixing all the datasets together
    picked, seen = [], {}
    for entry in manifest:
        if entry["condition"] != condition:
            continue
        if seen.get(entry["dataset"], 0) >= per_dataset:
            continue
        seen[entry["dataset"]] = seen.get(entry["dataset"], 0) + 1
        picked.append(entry)
    panels = [cv2.imread(e["path"]) for e in picked]
    captions = [f"{e['dataset']}\npred {e['n_pred']} / gt {e['n_gt']}" for e in picked]
    return contact_sheet(panels, captions, out_path,
                         f"YOLOV — {condition} frames across datasets "
                         f"(red = pred, green = GT)")


# videos mode

def pick_video(dataset, want_frames, rank=0):
    # finds the run of frames with the most annotated fish in it and returns
    # (frame file names, start index), or (None, 0) if there is nothing to draw.
    # every entry of dataset.videos is already one source video in temporal order
    # (fishdata.grouping.frame_key sorts them), so all we do here is pick which video
    # and where in it to start. going by the densest window instead of the longest
    # video keeps us off the quiet stretches of an empty weir cam. rank=1 takes the
    # second busiest instead, rank=2 the third, and so on
    scored = []
    for frames in dataset.videos:
        counts = [len(dataset.boxes.get(f, ())) for f in frames]
        n = min(want_frames, len(frames))
        # sliding sum of gt boxes over an n frame window
        running = sum(counts[:n])
        best, best_start = running, 0
        for i in range(n, len(counts)):
            running += counts[i] - counts[i - n]
            if running > best:
                best, best_start = running, i - n + 1
        scored.append((best, len(frames), frames, best_start))
    if not scored:
        return None, 0
    scored.sort(key=lambda s: (-s[0], -s[1]))
    _, _, frames, start = scored[min(rank, len(scored) - 1)]
    return frames, start


@torch.no_grad()
def render_video(model, dataset, frames, start, args, device, score_threshold, name, out_dir):
    # slide the clip window along the frame run and encode what comes out
    clip = dataset.clip
    offsets = list(range(-clip.frames_before * clip.stride,
                         clip.frames_after * clip.stride + 1, clip.stride))
    center_pos = clip.frames_before
    n = min(args.frames, len(frames))
    start = max(0, min(start, len(frames) - n))

    # neighbouring clips overlap a lot, so cache the decoded frames
    cache = {}

    def load(idx):
        idx = min(max(idx, 0), len(frames) - 1)
        if idx not in cache:
            image, boxes, _ = dataset._load_frame(frames[idx])
            cache[idx] = (image, boxes if frames[idx] in dataset.boxes else None)
        return cache[idx]

    panels, stats = [], []
    order = range(start, start + n)
    for chunk_start in tqdm(range(0, n, args.batch_size), desc=f"{name} video", leave=False):
        chunk = list(order)[chunk_start:chunk_start + args.batch_size]
        clips = torch.stack([
            torch.stack([load(c + o)[0] for o in offsets]) for c in chunk
        ])
        preds = predict_clip_batch(model, clips, device, score_threshold)
        for c, pred in zip(chunk, preds):
            image, gt = load(c)
            p = pred[center_pos]
            gt_text = "n/a" if gt is None else str(len(gt))
            # cv2 hershey fonts are ascii only, so keep the overlay text plain
            title = [f"{name} | {Path(frames[c]).stem[:46]}",
                     f"frame {c - start + 1}/{n}   pred {len(p['boxes'])}   gt {gt_text}   "
                     f"thr={score_threshold:g}"]
            panel = render_frame(image, p, gt if gt is not None else torch.zeros((0, 4)),
                                 title, score_threshold)
            panels.append(panel)
            stats.append({"frame": frames[c], "n_pred": len(p["boxes"]),
                          "n_gt": None if gt is None else len(gt)})
        # drop the cached frames the remaining chunks can no longer reach
        for key in [k for k in cache if k < chunk[0] - max(offsets) - 1]:
            del cache[key]

    out_dir.mkdir(parents=True, exist_ok=True)
    height, width = panels[0].shape[:2]
    mp4_path = out_dir / f"{name}.mp4"
    written = False
    # avc1 plays everywhere but is not always compiled into opencv, mp4v is the backup
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*fourcc),
                                 args.fps, (width, height))
        if writer.isOpened():
            for panel in panels:
                writer.write(panel)
            writer.release()
            if mp4_path.exists() and mp4_path.stat().st_size > 1024:
                written = True
                print(f"  {mp4_path} ({fourcc}, {len(panels)} frames, "
                      f"{mp4_path.stat().st_size / 1e6:.1f} MB)")
                break
        writer.release()
    if not written:
        print(f"  [warn] no mp4 encoder worked for {name}, writing the gif only")

    # gif fallback at half size and every other frame, keeps the file size sane
    gif_path = out_dir / f"{name}.gif"
    gif_frames = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)).resize(
        (width // 2, height // 2), Image.BILINEAR) for p in panels[::2]]
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:],
                       duration=int(2000 / args.fps), loop=0, optimize=True)
    print(f"  {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size / 1e6:.1f} MB)")

    strip = contact_sheet(panels[::max(1, len(panels) // 6)][:6],
                          [f"frame {i * max(1, len(panels) // 6)}" for i in range(6)],
                          out_dir / f"{name}_strip.png",
                          f"{name} — frames sampled along the detection video", cols=3)
    return {"dataset": name, "mp4": str(mp4_path) if written else None,
            "gif": str(gif_path), "strip": str(strip) if strip else None,
            "n_frames": len(panels),
            "video_id": Path(frames[start]).stem,
            "frames_with_pred": sum(1 for s in stats if s["n_pred"]),
            "total_pred": sum(s["n_pred"] for s in stats),
            "total_gt": sum(s["n_gt"] or 0 for s in stats)}


def run_videos(model, data_config, args, device, score_threshold):
    out_dir = Path(args.out) / "videos"
    results = []
    for name in args.datasets:
        spec = next(s for s in data_config.datasets if s.name == name)
        if spec.modality != "video":
            print(f"[skip] {name}: modality is {spec.modality!r}, not video")
            continue
        # num_clips=None keeps every annotated center frame, so dataset.videos ends
        # up holding the full frame list of each source video
        dataset = build_clip_dataset(data_config, name, args.split, None)
        if dataset is None:
            print(f"[skip] {name}: no {args.split} split on disk")
            continue
        frames, start = pick_video(dataset, args.frames, args.video_rank)
        if not frames:
            print(f"[skip] {name}: no grouped video frames")
            continue
        print(f"[{name}] {len(dataset.videos)} videos in val, rendering frames "
              f"{start}..{start + min(args.frames, len(frames))} of a {len(frames)} frame video")
        results.append(render_video(model, dataset, frames, start, args, device,
                                    score_threshold, name, out_dir))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["images", "videos"])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--config", default=DEFAULT_TRAIN_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--out", default="detections")
    ap.add_argument("--score-threshold", type=float, default=None,
                    help="defaults to the train config's score_threshold")
    ap.add_argument("--batch-size", type=int, default=8)
    # images mode
    ap.add_argument("--pool", type=int, default=400,
                    help="clips sampled per dataset before we bucket them by condition")
    ap.add_argument("--per-condition", type=int, default=3)
    ap.add_argument("--per-negative", type=int, default=3)
    # videos mode
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--video-rank", type=int, default=0,
                    help="0 is the busiest video in the split, 1 the next busiest, and so on")
    args = ap.parse_args()

    cfg, data_config = load_train_config(args.config)
    score_threshold = args.score_threshold
    if score_threshold is None:
        score_threshold = cfg.get("score_threshold", 0.3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(cfg, data_config, args.checkpoint, device)
    print(f"{args.checkpoint} on {device} (epoch {meta.get('epoch')}, "
          f"best_f1 {meta.get('best_f1'):.4f}), threshold {score_threshold:g}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.mode == "images":
        manifest = run_images(model, data_config, args, device, score_threshold)
        for condition in CONDITIONS:
            path = cross_dataset_sheet(manifest, args, condition,
                                       Path(args.out) / "contact_sheets"
                                       / f"_all_datasets_{condition}.png")
            if path:
                print(f"wrote {path}")
        (Path(args.out) / "images_manifest.json").write_text(json.dumps(manifest, indent=2))
    else:
        results = run_videos(model, data_config, args, device, score_threshold)
        (Path(args.out) / "videos_manifest.json").write_text(json.dumps(results, indent=2))
        for r in results:
            print(f"{r['dataset']}: {r['n_frames']} frames, "
                  f"{r['frames_with_pred']} with a detection, "
                  f"{r['total_pred']} predictions vs {r['total_gt']} GT boxes")


if __name__ == "__main__":
    main()
