# scores each dataset's val split on its own so the aggregate number can be broken
# down by imaging condition. writes metrics_per_dataset.{csv,json} to --out
# usage: python evaluate_yolov.py --datasets deep_vision nmarine --num-clips 300
# same model build and metrics as fishmodel/train.py, so these match val/* in tensorboard

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from fish_infer import (DEFAULT_CHECKPOINT, DEFAULT_TRAIN_CONFIG, build_clip_dataset,
                        clip_loader, dataset_names, load_model, load_train_config)
from fishmodel.metrics import DetectionScorer, MeanAveragePrecision


@torch.no_grad()
def score_dataset(model, loader, device, score_threshold, map_min_score,
                  scorer=None, map_metric=None, desc=""):
    # two tiers, same as evaluate() in fishmodel/train.py. predictions come out at
    # map_min_score so mAP gets a long ranked list, then they are filtered down to
    # score_threshold for the P/R counts. a map_min_score above 0 only cuts the far
    # tail, which is what keeps 300 detections per frame cheap to score
    local_scorer = DetectionScorer()
    local_map = MeanAveragePrecision()
    frames = gt_boxes = pred_boxes = 0

    for batch in tqdm(loader, desc=desc, leave=False):
        clip_predictions = model.predict(batch["frames"].to(device), map_min_score)
        # only the frames the loss mask keeps, ie the ones that are actually annotated
        predictions, targets = [], []
        for clip_pred, clip_boxes, clip_mask in zip(clip_predictions, batch["boxes"],
                                                    batch["loss_mask"]):
            for frame_pred, frame_boxes, keep in zip(clip_pred, clip_boxes, clip_mask):
                if keep:
                    predictions.append(frame_pred)
                    targets.append(frame_boxes)

        kept = [{"boxes": p["boxes"][p["scores"] >= score_threshold],
                 "scores": p["scores"][p["scores"] >= score_threshold]} for p in predictions]
        frames += len(predictions)
        gt_boxes += sum(len(t) for t in targets)
        pred_boxes += sum(len(p["boxes"]) for p in kept)

        local_map.update(predictions, targets)
        local_scorer.update(kept, targets)
        # these two are the pooled accumulators shared by every dataset
        if map_metric is not None:
            map_metric.update(predictions, targets)
        if scorer is not None:
            scorer.update(kept, targets)

    return {
        **local_scorer.compute(),
        **local_map.compute(),
        "frames": frames,
        "gt_boxes": gt_boxes,
        "pred_boxes": pred_boxes,
    }


def format_table(rows):
    header = (f"{'dataset':<26} {'clips':>6} {'frames':>7} {'GT':>7} {'pred':>7} "
              f"{'P':>7} {'R':>7} {'F1':>7} {'mAP50':>7} {'mAP75':>7} {'mAP5095':>8}")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['dataset']:<26} {r['clips']:>6} {r['frames']:>7} {r['gt_boxes']:>7} "
            f"{r['pred_boxes']:>7} {r['precision']:>7.3f} {r['recall']:>7.3f} "
            f"{r['f1']:>7.3f} {r['map_50']:>7.3f} {r['map_75']:>7.3f} {r['map_50_95']:>8.3f}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_TRAIN_CONFIG)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="dataset names from the data config, all of them by default")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--num-clips", type=int, default=200,
                    help="clips sampled per dataset, the data config uses 200 for val")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--score-threshold", type=float, default=None,
                    help="operating point for P/R/F1, defaults to the train config's")
    ap.add_argument("--map-min-score", type=float, default=0.01,
                    help="lowest scoring detection that reaches mAP, 0.0 keeps the whole list")
    ap.add_argument("--out", default="detections/metrics")
    args = ap.parse_args()

    cfg, data_config = load_train_config(args.config)
    score_threshold = args.score_threshold
    if score_threshold is None:
        score_threshold = cfg.get("score_threshold", 0.3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(cfg, data_config, args.checkpoint, device)
    print(f"loaded {args.checkpoint} onto {device}")
    print(f"  checkpoint metadata: epoch={meta.get('epoch')} best_f1={meta.get('best_f1')}")
    print(f"  stored metrics: {meta.get('metrics')}")
    print(f"  clip length {data_config.clip.length}, image size {data_config.image_size}, "
          f"score_threshold {score_threshold}")

    # score one dataset at a time, pooling into scorer/map_metric as we go
    names = args.datasets or dataset_names(data_config)
    scorer, map_metric = DetectionScorer(), MeanAveragePrecision()
    rows, started = [], time.time()

    for name in names:
        dataset = build_clip_dataset(data_config, name, args.split, args.num_clips)
        if dataset is None or not len(dataset):
            print(f"[skip] {name}: no {args.split} split on disk")
            continue
        loader = clip_loader(dataset, args.batch_size, args.num_workers)
        result = score_dataset(model, loader, device, score_threshold, args.map_min_score,
                               scorer, map_metric, desc=name)
        rows.append({"dataset": name, "clips": len(dataset), **result})
        print(f"  {name:<26} F1 {result['f1']:.3f}  P {result['precision']:.3f}  "
              f"R {result['recall']:.3f}  mAP50 {result['map_50']:.3f}  "
              f"({len(dataset)} clips, {result['frames']} annotated frames)")

    overall = {"dataset": "OVERALL (pooled)", "clips": sum(r["clips"] for r in rows),
               "frames": sum(r["frames"] for r in rows),
               "gt_boxes": sum(r["gt_boxes"] for r in rows),
               "pred_boxes": sum(r["pred_boxes"] for r in rows),
               **scorer.compute(), **map_metric.compute()}
    macro = {"dataset": "MEAN (per dataset)", "clips": overall["clips"],
             "frames": overall["frames"], "gt_boxes": overall["gt_boxes"],
             "pred_boxes": overall["pred_boxes"]}
    for key in ("precision", "recall", "f1", "map_50", "map_75", "map_50_95"):
        # r[key] == r[key] is false for nan, so empty datasets drop out of the mean
        valid = [r[key] for r in rows if r[key] == r[key]]
        macro[key] = sum(valid) / len(valid) if valid else float("nan")

    table = format_table(rows + [overall, macro])
    print(f"\n{table}\n\nevaluated in {time.time() - started:.0f}s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"checkpoint": args.checkpoint, "checkpoint_metadata": meta.get("metrics"),
               "checkpoint_epoch": meta.get("epoch"), "score_threshold": score_threshold,
               "map_min_score": args.map_min_score, "split": args.split,
               "clips_per_dataset": args.num_clips,
               "per_dataset": rows, "overall_pooled": overall, "mean_per_dataset": macro}
    (out / "metrics_per_dataset.json").write_text(json.dumps(payload, indent=2))
    columns = ["dataset", "clips", "frames", "gt_boxes", "pred_boxes", "precision",
               "recall", "f1", "map_50", "map_75", "map_50_95"]
    csv = [",".join(columns)]
    for r in rows + [overall, macro]:
        csv.append(",".join(str(r[c]) for c in columns))
    (out / "metrics_per_dataset.csv").write_text("\n".join(csv) + "\n")
    (out / "metrics_table.txt").write_text(table + "\n")
    print(f"wrote {out}/metrics_per_dataset.{{csv,json}}")


if __name__ == "__main__":
    main()
