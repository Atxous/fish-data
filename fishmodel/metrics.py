import torch


def box_iou(boxes_a, boxes_b):
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    top_left = torch.max(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.min(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min = 0) # clamp bc boxes that miss each other go negative
    intersection = wh[..., 0] * wh[..., 1]
    return intersection / (area_a[:, None] + area_b[None, :] - intersection).clamp(min=1e-9)


# precision/recall/f1 at one iou threshold, greedy matching by score
class DetectionScorer:
    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.tp = self.fp = self.fn = 0

    def update(self, predictions, targets):
        for pred, target_boxes in zip(predictions, targets):
            order = pred["scores"].argsort(descending=True)
            pred_boxes = pred["boxes"][order]
            if not len(target_boxes):
                self.fp += len(pred_boxes)
                continue
            if not len(pred_boxes):
                self.fn += len(target_boxes)
                continue
            ious = box_iou(pred_boxes, target_boxes)
            matched = torch.zeros(len(target_boxes), dtype=torch.bool)
            for row in ious:
                row = row.masked_fill(matched, 0)
                best = row.argmax()
                if row[best] >= self.iou_threshold:
                    matched[best] = True
                    self.tp += 1
                else:
                    self.fp += 1
            self.fn += int((~matched).sum())

    def compute(self):
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        return {"precision": precision, "recall": recall, "f1": f1}


# coco style box mAP for the single "fish" class, 101 point interpolated
# feed update() with a low or zero score threshold, the whole pr curve has to be in there
# or the AP just gets truncated
class MeanAveragePrecision:
    def __init__(self, iou_thresholds=None):
        self.iou_thresholds = iou_thresholds or [round(0.5 + 0.05 * i, 2) for i in range(10)]
        self.preds = []  # per frame: {"boxes": [k,4], "scores": [k]}
        self.targets = []  # per frame: gt boxes [m,4]

    def update(self, predictions, targets):
        for pred, target_boxes in zip(predictions, targets):
            self.preds.append({"boxes": pred["boxes"].cpu(), "scores": pred["scores"].cpu()})
            self.targets.append(target_boxes.cpu())

    def _average_precision(self, iou_threshold):
        # throw every frame's predictions into one pile, each tagged with the frame it came from
        entries = []  # (score, frame_idx, box)
        n_gt = 0
        for i, (pred, gt) in enumerate(zip(self.preds, self.targets)):
            n_gt += len(gt)
            for box, score in zip(pred["boxes"], pred["scores"]):
                entries.append((float(score), i, box))
        if n_gt == 0:
            return float("nan")
        if not entries:
            return 0.0
        entries.sort(key=lambda e: e[0], reverse=True)

        matched = {i: torch.zeros(len(gt), dtype=torch.bool) for i, gt in enumerate(self.targets)}
        tp = torch.zeros(len(entries))
        fp = torch.zeros(len(entries))
        for k, (_, i, box) in enumerate(entries):
            gt = self.targets[i]
            if not len(gt):
                fp[k] = 1
                continue
            ious = box_iou(box[None], gt)[0].masked_fill(matched[i], -1)
            best = int(ious.argmax())
            if ious[best] >= iou_threshold:
                matched[i][best] = True
                tp[k] = 1
            else:
                fp[k] = 1

        tp_cum = torch.cumsum(tp, 0)
        fp_cum = torch.cumsum(fp, 0)
        recall = tp_cum / n_gt
        precision = tp_cum / (tp_cum + fp_cum).clamp(min=1e-9)
        precision = precision.flip(0).cummax(0).values.flip(0) # monotonic envelope, coco does this too

        ap = 0.0
        for r in torch.linspace(0, 1, 101):
            mask = recall >= r
            ap += float(precision[mask].max()) if mask.any() else 0.0
        return ap / 101

    def compute(self):
        aps = {t: self._average_precision(t) for t in self.iou_thresholds}
        valid = [v for v in aps.values() if v == v] # drop the nans, those thresholds had no gt
        map_50_95 = sum(valid) / len(valid) if valid else float("nan")
        return {
            "map_50": aps.get(0.5, float("nan")),
            "map_75": aps.get(0.75, float("nan")),
            "map_50_95": map_50_95,
        }
