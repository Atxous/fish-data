# Vendored YOLOV

Trimmed copy of the model code from
[YuHengsss/YOLOV](https://github.com/YuHengsss/YOLOV) (commit
`fe777cbeeff92d3340d0424a83a6a0e906b97f17`), which is itself derived from
[Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX).
Both are Apache-2.0; each file below keeps an attribution header.

Paper: *YOLOV: Making Still Image Object Detectors Great at Video Object
Detection* (Shi et al., AAAI 2023).

## What was vendored

| file | upstream source | contents |
| --- | --- | --- |
| `network_blocks.py` | `yolox/models/network_blocks.py` | `BaseConv`, `DWConv`, `Bottleneck`, `SPPBottleneck`, `CSPLayer`, `Focus` |
| `darknet.py` | `yolox/models/darknet.py` | `CSPDarknet` |
| `yolo_pafpn.py` | `yolox/models/yolo_pafpn.py` | `YOLOPAFPN` |
| `losses.py` | `yolox/models/losses.py` | `IOUloss` |
| `box_ops.py` | `yolox/utils/boxes.py`, `yolox/utils/box_op.py` | `bboxes_iou`, `box_cxcywh_to_xyxy`, `generalized_box_iou` |
| `msa.py` | `yolox/models/post_trans.py` | `Attention_msa` -> `AttentionMSA`, `MSA_yolov` -> `MSAYolov` |
| `head.py` | `yolox/models/yolovp_msa.py` (+ the `post_process.py` helpers it calls) | `YOLOXHead` -> `YOLOVHead`: YOLOX decoupled head, SimOTA `get_losses`, feature selection, MSA refinement |

## Which head variant

The repo ships three aggregation heads. We vendored **`yolovp_msa.py` in its
`gmode` (global MSA) configuration** — the head that `exps/yolov/yolov_base.py`
builds and that the YOLOV paper describes. Not vendored:

* `v_plus_head.py` — the YOLOV++ head, which adds a decoupled regression branch,
  a re-confidence head and OTA-mode proposals. It targets long-range video with
  a local/global frame split we do not have.
* `yolov_msa_online.py` — the streaming variant with a frame bank, for online
  inference rather than training.

## Deliberate deviations

* **Per-clip aggregation.** Upstream treats an entire batch as one video and
  attends over every frame in it. We keep a real batch dimension so frames from
  different clips never attend to each other (`clip_size` in
  `YOLOVHead.forward`).
* **Background supervision on the refinement branch.** Upstream flags every
  non-positive proposal "no supervision", so the refined score is never trained
  against background. Since `predict()` ranks by that score, we supervise clear
  negatives (IoU < 0.3) too, ignore the 0.3–0.6 band, and normalise by the
  number of supervised proposals. This is the banding the YOLOV++ head sketches
  in a commented-out block.
* **Deleted branches.** Local aggregation (`lmode`/`both_mode`), OTA proposal
  mode, the re-confidence head, the L1 box loss, trajectory linking, TensorRT /
  deploy paths, dataloaders, the trainer and the evaluators. YOLOV's own
  `yolov_s` exp leaves all of the model-side ones off.
* **torch 2.x / numpy 2.x fixes.** Explicit `indexing="ij"` on `torch.meshgrid`,
  `F.normalize` instead of dividing by `torch.norm` (no nan on a zero feature),
  device-following tensors instead of `.to('cuda')` literals, `torch.cat`
  instead of in-place decode writes, and no `torch.cuda.*` calls on the CPU path.
