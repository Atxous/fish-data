# from YuHengsss/YOLOV @ fe777cbeeff92d3340d0424a83a6a0e906b97f17
# (yolox/models/yolovp_msa.py: YOLOXHead + the post_process.py bits it calls), orig megvii yolox, apache-2.0
# the paper's "gmode" head: yolox decoupled head, top-k proposals re-scored by attention across a clip
#
# changed: per-clip aggregation not per-batch (clip_size, so no cross-clip attention), branches on
# labels is not None instead of self.training so val can report a loss without flipping the model back
# into train mode, refine also supervises background (see _refine_targets), dropped lmode/both_mode local
# aggregation, OTA proposals, reconf head, L1 box loss, trajectory linking, single-img shortcut, cpu
# label-assign fallback and vis hooks (yolov's own yolov_s exp leaves every one of them off), meshgrid
# indexing= for the torch 2.x warning, no in-place decode writes (torch.cat), targets detached

import math

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from fishmodel.yolov.box_ops import bboxes_iou, box_cxcywh_to_xyxy, generalized_box_iou
from fishmodel.yolov.losses import IOUloss
from fishmodel.yolov.msa import MSAYolov
from fishmodel.yolov.network_blocks import BaseConv, DWConv


# yolox decoupled head + yolov's feature-selection/attention refinement. base head predicts obj/cls/box
# per anchor like yolox, then num_proposals proposals per frame (class-agnostic nms over the pre_topk most
# confident anchors), their cls features aggregated across the clip, linear_pred re-scores. training
# supervises both stages, inference ranks by obj * refined cls
class YOLOVHead(nn.Module):
    def __init__(
        self,
        num_classes,
        width=1.0,
        strides=(8, 16, 32),
        in_channels=(256, 512, 1024),
        act="silu",
        depthwise=False,
        heads=4,
        drop=0.0,
        use_score=True,
        num_proposals=30,
        sim_thresh=0.75,
        pre_nms=0.75,
        pre_topk=750,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_proposals = num_proposals
        self.pre_topk = pre_topk
        self.pre_nms = pre_nms
        self.sim_thresh = sim_thresh
        self.use_score = use_score
        self.strides = strides

        hidden = int(256 * width)
        self.trans = MSAYolov(dim=hidden, out_dim=4 * hidden, num_heads=heads, attn_drop=drop)
        self.linear_pred = nn.Linear(4 * hidden, num_classes + 1)  # +1 = "background"

        Conv = DWConv if depthwise else BaseConv
        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.cls_convs2 = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        def conv_tower():
            return nn.Sequential(
                Conv(hidden, hidden, ksize=3, stride=1, act=act),
                Conv(hidden, hidden, ksize=3, stride=1, act=act),
            )

        for channels in in_channels:
            self.stems.append(BaseConv(int(channels * width), hidden, ksize=1, stride=1, act=act))
            self.cls_convs.append(conv_tower())
            # YOLOV's extra cls tower: feeds the aggregation, kept separate so
            # cross-frame refinement can't disturb the single-frame classifier
            self.cls_convs2.append(conv_tower())
            self.reg_convs.append(conv_tower())
            self.cls_preds.append(nn.Conv2d(hidden, num_classes, kernel_size=1))
            self.reg_preds.append(nn.Conv2d(hidden, 4, kernel_size=1))
            self.obj_preds.append(nn.Conv2d(hidden, 1, kernel_size=1))

        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none")

    def initialize_biases(self, prior_prob):
        # low obj/cls prior, else the first steps drown in false positives
        bias = -math.log((1 - prior_prob) / prior_prob)
        for conv in list(self.cls_preds) + list(self.obj_preds):
            nn.init.constant_(conv.bias, bias)

    def forward(self, features, labels=None, clip_size=1, loss_mask=None):
        # features: 3 pafpn maps for clips*frames imgs, flattened clip-major
        # (flat frame index = clip * clip_size + frame). returns a scalar loss if
        # labels are given, else (boxes, scores) for every frame's refined proposals
        raw, cls_features, reg_features, grids, strides = [], [], [], [], []

        for level, (cls_conv, cls_conv2, reg_conv, stride, x) in enumerate(
            zip(self.cls_convs, self.cls_convs2, self.reg_convs, self.strides, features)
        ):
            x = self.stems[level](x)
            reg_feat = reg_conv(x)
            cls_feat = cls_conv(x)

            output = torch.cat(
                [
                    self.reg_preds[level](reg_feat),
                    self.obj_preds[level](reg_feat),
                    self.cls_preds[level](cls_feat),
                ],
                dim=1,
            )
            grid = self._grid(output.shape[-2:], output.device, output.dtype)
            raw.append(self._decode(output, grid, stride))
            grids.append(grid)
            strides.append(torch.full(grid.shape[:2], stride, device=x.device, dtype=x.dtype))

            cls_features.append(cls_conv2(x).flatten(2).transpose(1, 2))
            reg_features.append(reg_feat.flatten(2).transpose(1, 2))

        raw = torch.cat(raw, dim=1)  # [frames, anchors, 4 + 1 + classes], obj/cls still logits
        cls_features = torch.cat(cls_features, dim=1)  # [frames, anchors, hidden]
        reg_features = torch.cat(reg_features, dim=1)

        # first stage: pick the boxes worth talking to each other
        scores = raw[..., 4:].sigmoid()
        boxes = box_cxcywh_to_xyxy(raw[..., :4])
        prop_idx = self._select_proposals(boxes.detach(), scores.detach())
        gather = prop_idx.unsqueeze(-1)

        prop_boxes = boxes.gather(1, gather.expand(-1, -1, 4))
        prop_scores = scores.gather(1, gather.expand(-1, -1, scores.shape[-1]))
        prop_cls = self._aggregate(
            cls_features.gather(1, gather.expand(-1, -1, cls_features.shape[-1])),
            reg_features.gather(1, gather.expand(-1, -1, reg_features.shape[-1])),
            prop_scores,
            clip_size,
        )

        if labels is None:
            # YOLOV ranks detections by obj * refined cls
            return prop_boxes, prop_scores[..., :1] * prop_cls.sigmoid()

        keep = loss_mask if loss_mask is not None else raw.new_ones(raw.shape[0], dtype=torch.bool)
        if not bool(keep.any()):
            return raw.sum() * 0.0  # keep the graph connected on an all-unlabelled batch

        grids = torch.cat(grids, dim=1)
        return self.get_losses(
            grids[..., 0],
            grids[..., 1],
            torch.cat(strides, dim=1),
            labels[keep],
            raw[keep],
            prop_cls[keep],
            prop_idx[keep],
            prop_boxes[keep],
        )

    @staticmethod
    def _grid(size, device, dtype):
        height, width = size
        yv, xv = torch.meshgrid(
            torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
        )
        return torch.stack((xv, yv), 2).reshape(1, -1, 2).to(dtype)

    @staticmethod
    def _decode(output, grid, stride):
        # [b, 5+classes, h, w] -> [b, h*w, 5+classes], box in input pixels as cxcywh
        output = output.flatten(2).transpose(1, 2)
        xy = (output[..., :2] + grid) * stride
        wh = torch.exp(output[..., 2:4]) * stride
        return torch.cat([xy, wh, output[..., 4:]], dim=-1)

    def _select_proposals(self, boxes, scores):
        # class-agnostic top-k per frame, the rpn-like first stage. always returns
        # exactly num_proposals idxs (pads by repeating the best one) so the
        # aggregation tensors keep a fixed shape
        confidence = scores[..., 0] * scores[..., 1:].amax(-1)
        pre_topk = min(self.pre_topk, scores.shape[1])
        selected = []
        for frame in range(boxes.shape[0]):
            candidates = scores[frame, :, 0].topk(pre_topk).indices
            kept = torchvision.ops.nms(
                boxes[frame, candidates], confidence[frame, candidates], self.pre_nms
            )
            idx = candidates[kept[: self.num_proposals]]
            if len(idx) < self.num_proposals:
                idx = torch.cat([idx, idx[:1].repeat(self.num_proposals - len(idx))])
            selected.append(idx)
        return torch.stack(selected)

    def _aggregate(self, cls_features, reg_features, prop_scores, clip_size):
        # attention over every proposal of a clip -> refined class logits. the reshape
        # to [clips, frames*proposals, ...] is what confines attention to one clip, it
        # only ever mixes within a batch row
        frames, proposals = cls_features.shape[:2]
        clips = frames // clip_size

        def per_clip(x):
            return x.reshape(clips, clip_size * proposals, x.shape[-1])

        cls_score = None
        if self.use_score:
            cls_score = per_clip(prop_scores[..., 1:].amax(-1, keepdim=True))[..., 0]
        refined = self.trans(
            per_clip(cls_features), per_clip(reg_features), cls_score, sim_thresh=self.sim_thresh
        )
        # drop the trailing background logit, back to one row per frame
        return self.linear_pred(refined)[..., : self.num_classes].reshape(frames, proposals, -1)

    def get_losses(self, x_shifts, y_shifts, strides, labels, outputs, refined_cls, prop_idx, prop_boxes):
        bbox_preds = outputs[:, :, :4]
        obj_preds = outputs[:, :, 4:5]
        cls_preds = outputs[:, :, 5:]

        # padded label rows are all-zero, so this counts the real objects
        num_labels = (labels.sum(dim=2) > 0).sum(dim=1)
        total_anchors = outputs.shape[1]

        cls_targets, reg_targets, obj_targets, fg_masks = [], [], [], []
        ref_targets, ref_masks = [], []
        num_fg = 0.0

        for i in range(outputs.shape[0]):
            num_gt = int(num_labels[i])
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_anchors, 1))
                fg_mask = outputs.new_zeros(total_anchors, dtype=torch.bool)
                # nothing in the frame, so every proposal is background
                ref_target = outputs.new_zeros((self.num_proposals, self.num_classes))
                ref_mask = outputs.new_ones(self.num_proposals, dtype=torch.bool)
            else:
                gt_boxes = labels[i, :num_gt, 1:5]
                gt_classes = labels[i, :num_gt, 0]
                fg_mask, matched_classes, matched_ious, matched_gt, num_fg_img = self.get_assignments(
                    num_gt, total_anchors, gt_boxes, gt_classes,
                    bbox_preds[i], cls_preds[i], obj_preds[i], x_shifts, y_shifts, strides,
                )
                num_fg += num_fg_img
                onehot = F.one_hot(matched_classes.long(), self.num_classes).to(outputs.dtype)
                cls_target = onehot * matched_ious.unsqueeze(-1)
                obj_target = fg_mask.unsqueeze(-1).to(outputs.dtype)
                reg_target = gt_boxes[matched_gt]
                ref_target, ref_mask = self._refine_targets(
                    prop_idx[i], prop_boxes[i], fg_mask, cls_target, onehot, gt_boxes
                )

            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target)
            fg_masks.append(fg_mask)
            ref_targets.append(ref_target)
            ref_masks.append(ref_mask)

        cls_targets = torch.cat(cls_targets, 0)
        reg_targets = torch.cat(reg_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)
        ref_targets = torch.cat(ref_targets, 0)
        ref_masks = torch.cat(ref_masks, 0)

        num_fg = max(num_fg, 1)
        num_ref = max(int(ref_masks.sum()), 1)
        loss_iou = self.iou_loss(bbox_preds.reshape(-1, 4)[fg_masks], reg_targets).sum() / num_fg
        loss_obj = self.bcewithlog_loss(obj_preds.reshape(-1, 1), obj_targets).sum() / num_fg
        loss_cls = (
            self.bcewithlog_loss(cls_preds.reshape(-1, self.num_classes)[fg_masks], cls_targets).sum() / num_fg
        )
        loss_ref = (
            self.bcewithlog_loss(
                refined_cls.reshape(-1, self.num_classes)[ref_masks], ref_targets[ref_masks]
            ).sum()
            / num_ref
        )
        # YOLOX's 3x box weight, YOLOV's 2x on the refinement branch
        return 3.0 * loss_iou + loss_obj + loss_cls + 2.0 * loss_ref

    def _refine_targets(self, prop_idx, prop_boxes, fg_mask, cls_target, onehot, gt_boxes):
        # class target per aggregated proposal + the mask of which ones the loss covers.
        # positive if simota assigned its anchor, or iou >= 0.6 with a gt (target scaled
        # by that iou), negative below 0.3, ignored in between. targets are detached, no
        # gradient back into the boxes they came from.
        # NOTE: upstream only supervises positives here, we also push clear negatives
        # down bc predict() ranks by this score (the faster-rcnn-ish banding yolov++
        # sketches in a comment)
        num = len(prop_idx)
        target = cls_target.new_zeros((num, self.num_classes))

        _, iou = generalized_box_iou(prop_boxes.detach(), box_cxcywh_to_xyxy(gt_boxes))
        best_iou, best_gt = iou.max(dim=-1)
        positive = best_iou >= 0.6
        target[positive] = onehot[best_gt[positive]] * best_iou[positive, None]

        # SimOTA's assignment wins where it disagrees with the IoU rule
        fg_idx = torch.where(fg_mask)[0]
        match = prop_idx[:, None] == fg_idx[None, :]
        assigned = match.any(1)
        target[assigned] = cls_target.detach()[match.to(cls_target.dtype).argmax(1)[assigned]]

        return target, positive | assigned | (best_iou < 0.3)

    @torch.no_grad()
    def get_assignments(
        self, num_gt, total_anchors, gt_boxes, gt_classes,
        bbox_preds, cls_preds, obj_preds, x_shifts, y_shifts, strides,
    ):
        # simota: cost every (gt, candidate anchor) pair by cls + iou, then give each
        # gt its own dynamic number of positives
        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
            gt_boxes, x_shifts, y_shifts, strides, total_anchors, num_gt
        )

        bbox_preds = bbox_preds[fg_mask]
        cls_preds = cls_preds[fg_mask]
        obj_preds = obj_preds[fg_mask]

        pair_wise_ious = bboxes_iou(gt_boxes, bbox_preds, xyxy=False)
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)

        gt_cls = (
            F.one_hot(gt_classes.long(), self.num_classes)
            .to(cls_preds.dtype)
            .unsqueeze(1)
            .repeat(1, bbox_preds.shape[0], 1)
        )
        scores = (cls_preds.sigmoid() * obj_preds.sigmoid()).unsqueeze(0).repeat(num_gt, 1, 1)
        pair_wise_cls_loss = F.binary_cross_entropy(scores.sqrt(), gt_cls, reduction="none").sum(-1)

        cost = pair_wise_cls_loss + 3.0 * pair_wise_ious_loss + 100000.0 * (~is_in_boxes_and_center)
        return self.dynamic_k_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask)

    @staticmethod
    def get_in_boxes_info(gt_boxes, x_shifts, y_shifts, strides, total_anchors, num_gt):
        # candidate anchors: centre inside a gt box, or inside a fixed 4.5-stride
        # square around the gt centre
        strides = strides[0]
        x_centers = (x_shifts[0] * strides + 0.5 * strides).unsqueeze(0).repeat(num_gt, 1)
        y_centers = (y_shifts[0] * strides + 0.5 * strides).unsqueeze(0).repeat(num_gt, 1)
        cx, cy, w, h = (v.unsqueeze(1) for v in gt_boxes.unbind(-1))

        def inside(half_w, half_h):
            deltas = torch.stack(
                [
                    x_centers - (cx - half_w),
                    y_centers - (cy - half_h),
                    (cx + half_w) - x_centers,
                    (cy + half_h) - y_centers,
                ],
                dim=2,
            )
            return deltas.amin(-1) > 0.0

        radius = 4.5 * strides.unsqueeze(0)
        is_in_boxes = inside(0.5 * w, 0.5 * h)
        is_in_centers = inside(radius, radius)

        candidates = is_in_boxes.any(0) | is_in_centers.any(0)
        return candidates, is_in_boxes[:, candidates] & is_in_centers[:, candidates]

    @staticmethod
    def dynamic_k_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
        matching_matrix = torch.zeros_like(cost)
        # each gt gets as many positives as its top-10 IoUs sum to
        n_candidate_k = min(10, pair_wise_ious.shape[1])
        topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
        dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(cost[gt_idx], k=int(dynamic_ks[gt_idx]), largest=False)
            matching_matrix[gt_idx][pos_idx] = 1.0

        # an anchor claimed by several gts goes to the cheapest one
        contested = matching_matrix.sum(0) > 1
        if contested.any():
            cost_argmin = cost[:, contested].argmin(0)
            matching_matrix[:, contested] = 0.0
            matching_matrix[cost_argmin, contested] = 1.0

        matched = matching_matrix.sum(0) > 0.0
        fg_mask = fg_mask.clone()
        fg_mask[fg_mask.clone()] = matched

        matched_gt = matching_matrix[:, matched].argmax(0)
        return (
            fg_mask,
            gt_classes[matched_gt],
            (matching_matrix * pair_wise_ious).sum(0)[matched],
            matched_gt,
            int(matched.sum()),
        )
