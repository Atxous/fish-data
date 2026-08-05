# shared inference bits for evaluate_yolov.py and predict_detections.py. rebuilds
# the model from a train config the same way fishmodel/train.py does and hands back
# per-dataset ClipDatasets, so both scripts see the same pipeline. nothing here
# writes to runs/, checkpoints/ or data/

from pathlib import Path

import torch
import yaml

from fishdata.builder import SPLIT_SUFFIXES, collate_clips
from fishdata.config import ClipConfig, load_config
from fishdata.dataset import ClipDataset
from fishmodel.train import build_model

DEFAULT_TRAIN_CONFIG = "configs/train_config_yolov.yaml"
DEFAULT_CHECKPOINT = "runs/yolov/best.pt"

# same key in the stills and in the videos
GT_COLOR_RGB = (0, 220, 0) # green
PRED_COLOR_RGB = (255, 40, 40) # red


def load_train_config(path=DEFAULT_TRAIN_CONFIG):
    # gives back (train cfg dict, DataConfig). the train config can override the
    # clip window, same as fishmodel/train.py does at startup
    with open(path) as f:
        cfg = yaml.safe_load(f)
    data_config = load_config(cfg["data_config"])
    if "clip" in cfg:
        data_config.clip = ClipConfig(**cfg["clip"])
    return cfg, data_config


def load_model(cfg, data_config, checkpoint=DEFAULT_CHECKPOINT, device="cuda"):
    model_cfg = dict(cfg)
    # drop pretrained before building. the coco weights it downloads are
    # overwritten by the checkpoint anyway, so a cold run would hit the network
    # for nothing
    if "yolov" in model_cfg:
        model_cfg["yolov"] = {k: v for k, v in model_cfg["yolov"].items() if k != "pretrained"}
    model = build_model(model_cfg, data_config)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    # everything in the checkpoint that is not weights, ie epoch, best_f1, metrics
    meta = {k: v for k, v in state.items() if k not in ("model", "optimizer")}
    return model.to(device).eval(), meta


def dataset_names(data_config):
    return [spec.name for spec in data_config.datasets]


def build_clip_dataset(data_config, name, split="val", num_clips=None):
    # one dataset's ClipDataset, or None when that split is not on disk.
    # num_clips overrides num_samples from the config
    spec = next((s for s in data_config.datasets if s.name == name), None)
    if spec is None:
        raise KeyError(f"{name!r} is not in the data config")
    data_dir = data_config.root / f"{name}{SPLIT_SUFFIXES[split]}"
    if not data_dir.exists():
        return None
    if num_clips is not None:
        spec = _with_num_samples(spec, split, num_clips)
    return ClipDataset(
        spec=spec,
        data_dir=data_dir,
        clip=data_config.clip,
        image_size=data_config.image_size,
        loss_frames=data_config.loss_frames,
        split=split,
        seed=data_config.seed,
    )


def _with_num_samples(spec, split, num_clips):
    import copy

    spec = copy.deepcopy(spec)
    if isinstance(spec.num_samples, dict):
        spec.num_samples = {**spec.num_samples, split: num_clips}
    else:
        spec.num_samples = num_clips
    return spec


def clip_loader(dataset, batch_size=8, num_workers=4):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size = batch_size,
        shuffle = False,
        num_workers = num_workers,
        collate_fn = collate_clips,
    )


def frame_to_bgr(frame):
    # [3,H,W] float rgb in [0,1] -> HxWx3 uint8 bgr, which is what opencv wants
    import numpy as np

    rgb = (frame.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    return rgb[:, :, ::-1].copy()


def draw_boxes(image_bgr, boxes, color_rgb, scores=None, thickness=2, label_prefix=""):
    # boxes are xyxy in pixels of the 640x640 model input frame. drawn in place
    import cv2

    color_bgr = tuple(int(c) for c in reversed(color_rgb))
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color_bgr, thickness)
        if scores is not None:
            text = f"{label_prefix}{float(scores[i]):.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(y1, th + 3)
            cv2.rectangle(image_bgr, (x1, ty - th - 3), (x1 + tw + 2, ty + 1), color_bgr, -1)
            cv2.putText(image_bgr, text, (x1 + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return image_bgr


def banner(image_bgr, lines, height=None):
    # black caption bar stacked on top of the frame, so the image gets taller
    import cv2
    import numpy as np

    height = height or 18 * len(lines) + 8
    bar = np.zeros((height, image_bgr.shape[1], 3), dtype="uint8")
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (6, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, image_bgr])


def legend(image_bgr, score_threshold):
    # red/green key in the top right corner
    import cv2

    w = image_bgr.shape[1]
    x = w - 190
    cv2.rectangle(image_bgr, (x - 6, 4), (w - 4, 48), (0, 0, 0), -1)
    cv2.rectangle(image_bgr, (x, 12), (x + 16, 20), tuple(reversed(PRED_COLOR_RGB)), -1)
    cv2.putText(image_bgr, f"pred (>={score_threshold:g})", (x + 22, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(image_bgr, (x, 30), (x + 16, 38), tuple(reversed(GT_COLOR_RGB)), -1)
    cv2.putText(image_bgr, "ground truth", (x + 22, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return image_bgr


def find_repo_root():
    return Path(__file__).resolve().parent
