from pathlib import Path

import torch
import torchvision
from torch import nn

from fishmodel.yolov import YOLOPAFPN, YOLOVHead

CHECKPOINT_DIR = Path("checkpoints") # downloaded weights get cached here
YOLOX_S_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth" # megvii's coco yolox-s


def _resolve_checkpoint(source):
    # "yolox_s" or any url gets fetched once into checkpoints/, anything else is just a path
    if source == "yolox_s":
        source = YOLOX_S_URL
    if not str(source).startswith(("http://", "https://")):
        return Path(source)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / Path(source).name
    if not path.exists():
        torch.hub.download_url_to_file(source, str(path))
    return path


# yolov video detector for the single "fish" class. yolox-s runs on every frame, then yolov's
# attention head re-scores each frame's proposals using the whole clip
# same contract as FishVideoMask2Former, forward() gives back a scalar loss and predict() gives
# back per-clip per-frame boxes
class FishYOLOV(nn.Module):
    # just the cspdarknet inside the pafpn, everything else trains at full lr
    backbone_param_keywords = ("backbone.backbone.",)

    def __init__(
        self,
        pretrained=None,
        depth=0.33,
        width=0.5,
        num_proposals=30,
        heads=4,
        drop=0.0,
        sim_thresh=0.75,
        pre_nms=0.75,
        pre_topk=750,
        nms_threshold=0.5,
        max_detections=300,
    ):
        super().__init__()
        in_channels = (256, 512, 1024)
        self.backbone = YOLOPAFPN(depth, width, in_channels = in_channels)
        self.head = YOLOVHead(
            num_classes = 1,
            width = width,
            in_channels = in_channels,
            heads = heads,
            drop = drop,
            num_proposals = num_proposals,
            sim_thresh = sim_thresh,
            pre_nms = pre_nms,
            pre_topk = pre_topk,
        )
        self.head.initialize_biases(1e-2) # prior on the objectness bias, keeps early loss sane
        # yolox's own batchnorm settings, the torch defaults smooth way too slowly at detection batch sizes
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = 1e-3
                module.momentum = 0.03

        self.nms_threshold = nms_threshold
        self.max_detections = max_detections
        if pretrained:
            self.load_pretrained(pretrained)

    def load_pretrained(self, source):
        # coco yolox weights. the 80 way class heads don't fit our 1 way ones so those get skipped
        # cls_convs2 is yolov's addition and has nothing to load from, so we seed it from cls_convs
        # (same structure) instead of from noise
        path = _resolve_checkpoint(source)
        checkpoint = torch.load(path, map_location = "cpu", weights_only = False)
        state = checkpoint.get("model", checkpoint)

        own = self.state_dict()
        loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        mirrored = {
            k.replace("head.cls_convs.", "head.cls_convs2."): v
            for k, v in loaded.items()
            if k.startswith("head.cls_convs.")
        }
        loaded.update({k: v for k, v in mirrored.items() if k in own and own[k].shape == v.shape})

        self.load_state_dict(loaded, strict=False)
        skipped = sorted(set(state) - set(loaded))
        print(
            f"loaded {len(loaded)}/{len(own)} tensors from {path} "
            f"({len(mirrored)} mirrored into cls_convs2, {len(skipped)} unused from the checkpoint)"
        )
        return len(loaded)

    def _preprocess(self, clips):
        # [B,T,3,H,W] rgb in [0,1] -> [B*T,3,H,W] bgr in [0,255]
        # the coco weights want bgr 0-255 and unnormalised, so we do it here instead of in the
        # data pipeline to keep the dataset model agnostic
        return clips.flatten(0, 1).flip(1) * 255.0

    def _labels(self, boxes, device):
        # per frame xyxy lists -> yolox's dense [frames, max_objs, 5] of (class, cx, cy, w, h)
        # degenerate boxes get dropped bc yolox counts objects by "row is not all zeros"
        per_frame = [frame_boxes for clip in boxes for frame_boxes in clip]
        kept = []
        for frame_boxes in per_frame:
            widths = frame_boxes[:, 2] - frame_boxes[:, 0]
            heights = frame_boxes[:, 3] - frame_boxes[:, 1]
            kept.append(frame_boxes[(widths > 0) & (heights > 0)])

        max_objs = max(1, max(len(b) for b in kept))
        labels = torch.zeros(len(kept), max_objs, 5, device=device)
        for i, frame_boxes in enumerate(kept):
            if not len(frame_boxes):
                continue
            frame_boxes = frame_boxes.to(device)
            labels[i, : len(frame_boxes), 1] = (frame_boxes[:, 0] + frame_boxes[:, 2]) / 2
            labels[i, : len(frame_boxes), 2] = (frame_boxes[:, 1] + frame_boxes[:, 3]) / 2
            labels[i, : len(frame_boxes), 3] = frame_boxes[:, 2] - frame_boxes[:, 0]
            labels[i, : len(frame_boxes), 4] = frame_boxes[:, 3] - frame_boxes[:, 1]
        return labels

    def forward(self, clips, boxes=None, masks=None, loss_mask=None):
        # masks are ignored, this one is box only
        # with no boxes you get the raw (boxes, scores) proposals back, predict() is the usable path
        frames = clips.shape[1]
        features = self.backbone(self._preprocess(clips))
        if boxes is None:
            return self.head(features, clip_size=frames)

        if loss_mask is not None:
            loss_mask = loss_mask.reshape(-1).to(clips.device)
        return self.head(
            features,
            labels=self._labels(boxes, clips.device),
            clip_size=frames,
            loss_mask=loss_mask,
        )

    @torch.no_grad()
    def predict(self, clips, score_threshold=0.5):
        # per clip, a list over frames of {"boxes": [k,4] xyxy, "scores": [k]}
        # evaluate() passes 0.0 to get the full ranked list for mAP, which is why we cap
        # detections per frame
        was_training = self.training
        self.eval()
        try:
            batch, frames = clips.shape[:2]
            height, width = clips.shape[-2:]
            boxes, scores = self.forward(clips)
        finally:
            self.train(was_training)

        boxes = boxes.reshape(batch, frames, -1, 4).float().cpu()
        # squash the class axis (we only have one), then split back into clip/frame
        scores = scores.amax(-1).reshape(batch, frames, -1).float().cpu()

        results = []
        for clip_boxes, clip_scores in zip(boxes, scores):
            clip = []
            for frame_boxes, frame_scores in zip(clip_boxes, clip_scores):
                keep = frame_scores >= score_threshold
                frame_boxes, frame_scores = frame_boxes[keep], frame_scores[keep]
                order = torchvision.ops.nms(frame_boxes, frame_scores, self.nms_threshold)
                order = order[: self.max_detections]
                frame_boxes = frame_boxes[order]
                frame_boxes[:, 0::2] = frame_boxes[:, 0::2].clamp(0, width)
                frame_boxes[:, 1::2] = frame_boxes[:, 1::2].clamp(0, height)
                clip.append({"boxes": frame_boxes, "scores": frame_scores[order]})
            results.append(clip)
        return results
