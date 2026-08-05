# from YuHengsss/YOLOV @ fe777cbeeff92d3340d0424a83a6a0e906b97f17
# (yolox/utils/boxes.py, yolox/utils/box_op.py), orig megvii yolox, apache-2.0

import torch


def box_cxcywh_to_xyxy(x):
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _intersection_union(boxes_a, boxes_b):
    top_left = torch.max(boxes_a[:, None, :2], boxes_b[:, :2])
    bottom_right = torch.min(boxes_a[:, None, 2:], boxes_b[:, 2:])
    intersection = torch.prod((bottom_right - top_left).clamp(min=0), 2)
    area_a = torch.prod(boxes_a[:, 2:] - boxes_a[:, :2], 1)
    area_b = torch.prod(boxes_b[:, 2:] - boxes_b[:, :2], 1)
    return intersection, area_a[:, None] + area_b - intersection


def bboxes_iou(boxes_a, boxes_b, xyxy=True):
    # pairwise iou matrix [len(a), len(b)], xyxy=False reads the boxes as cxcywh
    if not xyxy:
        boxes_a = box_cxcywh_to_xyxy(boxes_a)
        boxes_b = box_cxcywh_to_xyxy(boxes_b)
    intersection, union = _intersection_union(boxes_a, boxes_b)
    return intersection / union.clamp(min=1e-9)


def generalized_box_iou(boxes_a, boxes_b):
    # giou and plain iou for xyxy boxes, both [len(a), len(b)]
    # dropped upstream's well-formed-box assert, callers only pass decoded preds
    # (w, h = exp(...) > 0) and clipped targets
    intersection, union = _intersection_union(boxes_a, boxes_b)
    iou = intersection / union.clamp(min=1e-9)

    top_left = torch.min(boxes_a[:, None, :2], boxes_b[:, :2])
    bottom_right = torch.max(boxes_a[:, None, 2:], boxes_b[:, 2:])
    enclosing = torch.prod((bottom_right - top_left).clamp(min=0), 2)
    return iou - (enclosing - union) / enclosing.clamp(min=1e-9), iou
