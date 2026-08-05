# Models

Both models take a clip `[B, T, 3, H, W]` of RGB frames in `[0, 1]` and share one
contract, so `fishmodel/train.py` is model-agnostic:

* `forward(clips, boxes=None, masks=None, loss_mask=None)` — returns a scalar
  loss when targets are given.
* `predict(clips, score_threshold)` — returns, per clip, a list over frames of
  `{"boxes": [k,4] float32 xyxy in input pixels, "scores": [k]}` on CPU.
* `backbone_param_keywords` *(optional)* — substrings naming the pretrained
  params that should get the reduced learning rate.
* `predict_center_masks(clips, score_threshold)` *(optional)* — segmentation
  models expose this so TensorBoard can paint their masks; box-only models
  don't, and get their predicted boxes outlined instead.

`build_model(cfg, data_config)` picks the model from the config's `model:` key.

## `model: video_mask2former`

Video Mask2Former on top of the pretrained HuggingFace image model
(`fishmodel/video_mask2former.py`). Config keys: `checkpoint`, `mask_loss`
(`segmentation` | `rectangle` | `projection`); the clip length comes from the
data config.

## `model: yolov`

YOLOV (`fishmodel/fish_yolov.py`): a YOLOX-S detector per frame plus attention
across the clip's proposals, so a fish that one frame shows only as a blur is
re-scored from the frames that saw it clearly. Box-only — `masks` are ignored.
Vendored model code and its provenance live in
[`fishmodel/yolov/`](yolov/README.md).

Config keys live under a `yolov:` section and are passed straight to
`FishYOLOV.__init__`: `pretrained` (`yolox_s`, a URL, or a local path; downloads
into `checkpoints/`), `depth`, `width`, `num_proposals`, `heads`, `drop`,
`sim_thresh`, `pre_nms`, `pre_topk`, `nms_threshold`, `max_detections`.

## Running

```
# full dataset compilation (bbox)
python -m fishmodel.train --config configs/train_config_yolov.yaml
python -m fishmodel.train --config configs/train_config.yaml

# deepfish-only smoke configs
python -m fishmodel.train --config configs/train_config_yolov_deepfish.yaml
python -m fishmodel.train --config configs/train_config_deepfish.yaml
```

Validation normally runs at epoch end (`val/*` in TensorBoard). Set
`eval_every_steps: N` in the train config to also evaluate every `N` optimizer
steps — val loss, precision/recall/F1, mAP and a prediction panel logged under
`val_step/*` against the global step. It reads the first `eval_steps_batches`
val batches (default 50), so those numbers are a subset signal and won't match
the full-val `val/*` series.
