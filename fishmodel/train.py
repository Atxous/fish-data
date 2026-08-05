# training loop for the fish detectors, models and their config keys are in fishmodel/README.md
# python -m fishmodel.train --config configs/train_config_yolov.yaml

import argparse
import os
from datetime import datetime

import torch
import torch.multiprocessing
import torch.nn.functional as F
import yaml
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from fishdata import build_dataloader, load_config
from fishdata.config import ClipConfig
from fishmodel.fish_yolov import FishYOLOV
from fishmodel.metrics import DetectionScorer, MeanAveragePrecision
from fishmodel.video_mask2former import FishVideoMask2Former

CONFIG_PATH = "configs/train_config.yaml" # default, override with --config

# batches are nested lists of tons of little per-frame tensors and the default file_descriptor
# strategy burns one fd per storage, so long runs hit the fd limit and die with
# "received 0 items of ancdata"
torch.multiprocessing.set_sharing_strategy("file_system")


def build_model(cfg, data_config):
    # every model takes clips and implements forward(...)->loss and predict(clips, threshold)->boxes
    # per clip per frame, so the loop below never has to care which one it got
    name = cfg.get("model", "video_mask2former")
    if name == "video_mask2former":
        return FishVideoMask2Former(
            cfg["checkpoint"], num_frames = data_config.clip.length, mask_loss = cfg["mask_loss"]
        )
    if name == "yolov":
        return FishYOLOV(**cfg.get("yolov", {}))
    raise ValueError(f"unknown model {name!r}, expected video_mask2former or yolov")


def compute_loss(model, batch, device):
    clips = batch["frames"].to(device)
    boxes = [[frame_boxes.to(device) for frame_boxes in clip] for clip in batch["boxes"]]
    masks = [
        None if clip_masks is None else [frame_masks.to(device) for frame_masks in clip_masks]
        for clip_masks in batch["masks"]
    ]
    return model(clips, boxes, masks, batch["loss_mask"])


def predict_annotated(model, batch, device, score_threshold):
    # only score the frames that actually have annotations
    predictions, targets = [], []
    clip_predictions = model.predict(batch["frames"].to(device), score_threshold)
    for clip_pred, clip_boxes, clip_mask in zip(clip_predictions, batch["boxes"], batch["loss_mask"]):
        for frame_pred, frame_boxes, keep in zip(clip_pred, clip_boxes, clip_mask):
            if keep:
                predictions.append(frame_pred)
                targets.append(frame_boxes)
    return predictions, targets


def make_optimizer(model, cfg):
    # pretrained backbone gets a smaller lr so we don't wreck it
    # a model names its own backbone params with backbone_param_keywords, default is mask2former's
    # swin encoder
    keywords = getattr(model, "backbone_param_keywords", ("pixel_level_module.encoder",))
    backbone, rest = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (backbone if any(k in name for k in keywords) else rest).append(param)
    return torch.optim.AdamW(
        [{"params": backbone, "lr": cfg["lr"] * cfg["backbone_lr_factor"]},
        {"params": rest, "lr": cfg["lr"]}],
        weight_decay = cfg["weight_decay"],
    )


def train_one_epoch(model, loader, optimizer, device, grad_clip, epoch, writer=None,
                    val_loader=None, vis_batch=None, score_threshold=0.5,
                    eval_every_steps=None, eval_steps_batches=50):
    model.train()
    total = 0
    train_progress = tqdm(loader, total=len(loader), desc=f"Epoch {epoch+1}")
    for step, batch in enumerate(train_progress):
        loss = compute_loss(model, batch, device)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item()
        train_progress.set_postfix({"Loss": f"{loss.item():.4f}"})
        global_step = epoch * len(loader) + step
        if writer is not None:
            writer.add_scalar("train/loss_step", loss.item(), global_step)
        # mid epoch feedback, an epoch is ~13.5k steps on the full compilation and waiting for
        # the epoch-end eval to see if anything is working takes forever
        if (writer is not None and val_loader is not None and eval_every_steps
                and global_step and global_step % eval_every_steps == 0):
            log_step_eval(model, val_loader, vis_batch, device, writer, global_step,
                          score_threshold, eval_steps_batches)
    return total / max(len(loader), 1)


# distinct colors so overlapping fish stay tellable apart
PALETTE = torch.tensor(
    [[1.0, 0.2, 0.2], [0.2, 0.6, 1.0], [0.2, 1.0, 0.4],
     [1.0, 0.8, 0.2], [0.8, 0.3, 1.0], [0.2, 1.0, 1.0]]
)


def overlay_masks(frame, masks, alpha=0.5):
    # frame [3,H,W] in [0,1], masks [k,H,W] bool, one color per instance
    out = frame.clone()
    for j, mask in enumerate(masks):
        color = PALETTE[j % len(PALETTE)].view(3, 1, 1)
        out = torch.where(mask.bool(), (1 - alpha) * out + alpha * color, out)
    return out.clamp(0, 1)


def draw_boxes(frame, boxes, color=(1.0, 1.0, 1.0), thickness=2):
    out = frame.clone()
    height, width = out.shape[-2:]
    edge = torch.tensor(color).view(3, 1, 1)
    for x1, y1, x2, y2 in boxes.round().long().tolist():
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width - 1), min(y2, height - 1)
        out[:, y1 : y2 + 1, x1 : x1 + thickness] = edge
        out[:, y1 : y2 + 1, x2 - thickness + 1 : x2 + 1] = edge
        out[:, y1 : y1 + thickness, x1 : x2 + 1] = edge
        out[:, y2 - thickness + 1 : y2 + 1, x1 : x2 + 1] = edge
    return out


def mask_edges(masks, thickness=2):
    # boundary band (thickness px) of each [k,H,W] instance mask
    # maxpool on the negative is an erosion, so mask minus eroded mask leaves the outline
    m = masks.float()[None]
    eroded = -F.max_pool2d(-m, kernel_size = 2 * thickness + 1, stride = 1, padding = thickness)
    return (m - eroded)[0] > 0.5


def draw_mask_outline(frame, masks, color=(0.2, 1.0, 0.2), thickness=2):
    if not len(masks):
        return frame
    band = mask_edges(masks, thickness).any(0)
    edge = torch.tensor(color).view(3, 1, 1)
    return torch.where(band, edge, frame).clamp(0, 1)


PREDICTION_COLOR = (1.0, 0.3, 0.1)


@torch.no_grad()
def log_predictions(model, batch, device, writer, step, score_threshold, max_samples=4,
                    tag="val/predictions"):
    # center frame of each clip, predictions drawn on top of ground truth (green mask outline,
    # or a white box when the dataset has no masks)
    # segmenting models paint their masks as a color fill, box only models just get boxes
    was_training = model.training
    model.eval()
    clips = batch["frames"][:max_samples].to(device)
    center = clips.shape[1] // 2

    predicted_masks = predicted_boxes = None
    if hasattr(model, "predict_center_masks"):
        predicted_masks = model.predict_center_masks(clips, score_threshold)
    else:
        predicted_boxes = model.predict(clips, score_threshold)

    panels = []
    for i in range(clips.shape[0]):
        panel = clips[i, center].cpu()
        if predicted_masks is not None:
            panel = overlay_masks(panel, predicted_masks[i])
        gt_masks = batch["masks"][i]
        if gt_masks is not None:
            panel = draw_mask_outline(panel, gt_masks[center])
        else:
            panel = draw_boxes(panel, batch["boxes"][i][center])
        if predicted_boxes is not None:
            panel = draw_boxes(panel, predicted_boxes[i][center]["boxes"], color=PREDICTION_COLOR)
        panels.append(panel)
    writer.add_image(tag, torch.cat(panels, dim=-1), step)
    if was_training:
        model.train()


def _filter_by_score(pred, threshold):
    keep = pred["scores"] >= threshold
    return {"boxes": pred["boxes"][keep], "scores": pred["scores"][keep]}


@torch.no_grad()
def evaluate(model, loader, device, score_threshold, max_batches=None):
    # max_batches caps how many batches we eat. the val loader is unshuffled so that's a
    # deterministic slice, same images every time
    # mid epoch numbers are comparable to each other but not to the full val numbers at epoch end
    model.eval()
    total = 0
    batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    scorer = DetectionScorer()
    map_metric = MeanAveragePrecision()
    # a partial pass leaves the bar stranded under 100%, so don't keep it around
    progress = tqdm(loader, total=batches, desc="Validation", leave=max_batches is None)
    for i, batch in enumerate(progress):
        if i >= batches:
            break
        total += compute_loss(model, batch, device).item()
        # no score threshold here so mAP sees the full ranked list, p/r/f1 gets the real
        # score_threshold applied a line down
        predictions, targets = predict_annotated(model, batch, device, 0.0)
        map_metric.update(predictions, targets)
        scorer.update([_filter_by_score(p, score_threshold) for p in predictions], targets)
    progress.close()
    return total / max(batches, 1), {**scorer.compute(), **map_metric.compute()}


def log_step_eval(model, loader, vis_batch, device, writer, global_step, score_threshold,
                  max_batches=50):
    # eval on a bounded slice of val partway through the epoch, logged against the global step
    # these are subset numbers so they won't line up with the epoch-end val series, which is why
    # they go on their own tags. mixing step indexed and epoch indexed points on one tag makes
    # a garbage chart
    val_loss, metrics = evaluate(model, loader, device, score_threshold, max_batches)
    writer.add_scalar("val_step/loss", val_loss, global_step)
    writer.add_scalar("val_step/precision", metrics["precision"], global_step)
    writer.add_scalar("val_step/recall", metrics["recall"], global_step)
    writer.add_scalar("val_step/f1", metrics["f1"], global_step)
    writer.add_scalar("val_step/mAP_50", metrics["map_50"], global_step)
    writer.add_scalar("val_step/mAP_75", metrics["map_75"], global_step)
    writer.add_scalar("val_step/mAP_50_95", metrics["map_50_95"], global_step)
    if vis_batch is not None:
        log_predictions(model, vis_batch, device, writer, global_step, score_threshold,
                        tag="val_step/predictions")
    tqdm.write(
        f"  step {global_step}: val loss {val_loss:.4f}, f1 {metrics['f1']:.4f}, "
        f"mAP@.50 {metrics['map_50']:.4f} (only {max_batches} val batches)"
    )
    model.train() # evaluate() left it in eval mode
    return val_loss, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH, help="train config yaml to use")
    parser.add_argument("--resume", action="store_true",
                        help="pick up from <output_dir>/last.pt if it's there (model, optimizer, epoch)")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_config = load_config(cfg["data_config"])
    if "clip" in cfg:
        data_config.clip = ClipConfig(**cfg["clip"])

    train_loader = build_dataloader(data_config, "train", cfg["batch_size"], num_workers = cfg["num_workers"])
    val_loader = build_dataloader(data_config, "val", cfg["batch_size"], num_workers = cfg["num_workers"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"training on {device}")

    model = build_model(cfg, data_config).to(device)
    optimizer = make_optimizer(model, cfg)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_f1 = 0
    checkpoint_path = output_dir / "last.pt"
    if args.resume and not checkpoint_path.exists():
        print(f"--resume: no {checkpoint_path} yet, starting fresh")
    elif args.resume:
        checkpoint = torch.load(checkpoint_path, map_location = device, weights_only = False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint.get("best_f1", 0)
        print(f"resumed from {checkpoint_path}: starting at epoch {start_epoch + 1}")

    # every run gets its own subdir, otherwise tensorboard smushes them into one series
    tb_root = Path(cfg["log_dir"]) if cfg.get("log_dir") else output_dir / "tensorboard"
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    if os.environ.get("SLURM_JOB_ID"):
        run_name += f"-job{os.environ['SLURM_JOB_ID']}"
    log_dir = tb_root / run_name
    writer = SummaryWriter(log_dir)
    print(f"logging to tensorboard at {log_dir} (run: tensorboard --logdir {tb_root})")

    # same batch every time so we can watch the same images get better across epochs
    vis_batch = next(iter(val_loader))

    for epoch in range(start_epoch, cfg["epochs"]):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, cfg["grad_clip"], epoch, writer,
            val_loader=val_loader, vis_batch=vis_batch, score_threshold=cfg["score_threshold"],
            eval_every_steps=cfg.get("eval_every_steps"),
            eval_steps_batches=cfg.get("eval_steps_batches") or 50,
        )
        val_loss, metrics = evaluate(model, val_loader, device, cfg["score_threshold"])
        print(
            f"---------------\nEpoch: {epoch+1}, train loss: {train_loss:.4f}, val loss: {val_loss:.4f}, "
            f"precision: {metrics['precision']:.4f}, recall: {metrics['recall']:.4f}, f1: {metrics['f1']:.4f}, "
            f"mAP@.50: {metrics['map_50']:.4f}, mAP@[.50:.95]: {metrics['map_50_95']:.4f}"
        )

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/precision", metrics["precision"], epoch)
        writer.add_scalar("val/recall", metrics["recall"], epoch)
        writer.add_scalar("val/f1", metrics["f1"], epoch)
        writer.add_scalar("val/mAP_50", metrics["map_50"], epoch)
        writer.add_scalar("val/mAP_75", metrics["map_75"], epoch)
        writer.add_scalar("val/mAP_50_95", metrics["map_50_95"], epoch)
        log_predictions(model, vis_batch, device, writer, epoch, cfg["score_threshold"])

        # last.pt is what --resume picks up, best.pt is the one we actually keep
        improved = metrics["f1"] >= best_f1
        best_f1 = max(best_f1, metrics["f1"])
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "best_f1": best_f1,
        }
        torch.save(state, output_dir / "last.pt")
        if improved:
            torch.save(state, output_dir / "best.pt")

    writer.close()
