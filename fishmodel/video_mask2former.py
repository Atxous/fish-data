import torch
import torch.nn.functional as F
from torch import nn
from transformers import Mask2FormerForUniversalSegmentation

from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss

IMAGENET_MEAN = [0.485, 0.456, 0.406] # what the pretrained backbone was normalised with
IMAGENET_STD = [0.229, 0.224, 0.225]


def boxes_to_masks(boxes, height, width):
    # filled rectangle per box, clamped into the frame and never smaller than a pixel
    masks = torch.zeros((len(boxes), height, width), dtype=torch.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes.round().long().tolist()):
        x1 = min(max(x1, 0), width - 1)
        y1 = min(max(y1, 0), height - 1)
        masks[i, y1 : max(min(y2, height), y1 + 1), x1 : max(min(x2, width), x1 + 1)] = 1.0
    return masks


def projection_dice_loss(pred_projections, target_projections, num_masks):
    numerator = 2 * (pred_projections * target_projections).sum(-1)
    denominator = pred_projections.sum(-1) + target_projections.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / (num_masks + 1e-8)


def dice_loss(pred_masks, target_masks, num_masks):
    pred_masks = pred_masks.flatten(1)
    target_masks = target_masks.flatten(1)
    numerator = 2 * (pred_masks * target_masks).sum(-1)
    denominator = pred_masks.sum(-1) + target_masks.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / (num_masks + 1e-8)


def bce_loss(pred_logits, target_masks, num_masks):
    loss = F.binary_cross_entropy_with_logits(
        pred_logits.flatten(1), target_masks.flatten(1), reduction="none"
    )
    return loss.mean(-1).sum() / (num_masks + 1e-8)


# boxinst style box supervision, only the mask's x/y projections have to match the box extents
# so the model is still free to segment the actual fish inside it
class ProjectionMask2FormerLoss(Mask2FormerLoss):
    def loss_masks(self, masks_queries_logits, mask_labels, indices, num_masks):
        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        pred_masks = masks_queries_logits[src_idx]
        target_masks, _ = self._pad_images_to_max_in_batch(mask_labels)
        target_masks = target_masks[tgt_idx]
        pred_masks = F.interpolate(
            pred_masks[:, None], size=target_masks.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0].sigmoid()
        return {
            "loss_mask": projection_dice_loss(pred_masks.amax(-2), target_masks.amax(-2), num_masks),
            "loss_dice": projection_dice_loss(pred_masks.amax(-1), target_masks.amax(-1), num_masks),
        }


# the normal mask2former mask supervision, per pixel bce + dice against each matched query's target
# on box derived rectangle targets this just teaches it to fill in the whole box
class SegmentationMask2FormerLoss(Mask2FormerLoss):
    def loss_masks(self, masks_queries_logits, mask_labels, indices, num_masks):
        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        pred_logits = masks_queries_logits[src_idx]
        target_masks, _ = self._pad_images_to_max_in_batch(mask_labels)
        target_masks = target_masks[tgt_idx]
        pred_logits = F.interpolate(
            pred_logits[:, None], size=target_masks.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0]
        return {
            "loss_mask": bce_loss(pred_logits, target_masks, num_masks),
            "loss_dice": dice_loss(pred_logits.sigmoid(), target_masks, num_masks),
        }


def to_sequence(x):
    '''[B,T,C,L] -> [T*L,B,C], the layout the decoder wants'''
    batch, frames, channels, length = x.shape
    return x.permute(1, 3, 0, 2).reshape(frames * length, batch, channels)


# each query's mask volume across the whole clip, plus the attention mask the next decoder
# layer needs
class VideoMaskPredictor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.mask_embedder = base.mask_embedder
        self.num_heads = base.num_heads

    def forward(self, outputs, pixel_embeddings, attention_mask_target_size=None):
        mask_embeddings = self.mask_embedder(outputs.transpose(0, 1))
        mask_volumes = torch.einsum("bqc, btchw -> bqthw", mask_embeddings, pixel_embeddings)

        batch, queries, frames = mask_volumes.shape[:3]
        attention_mask = F.interpolate(
            mask_volumes.flatten(1, 2),
            size=attention_mask_target_size,
            mode="bilinear",
            align_corners=False,
        ).view(batch, queries, frames, *attention_mask_target_size)
        attention_mask = attention_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        attention_mask = (attention_mask.flatten(0, 1) < 0.5).bool().detach()
        return mask_volumes, attention_mask


# video mask2former bolted on top of the pretrained image model
# cross attention gets to see the whole clip, a temporal embedding is added to the positional
# encodings, and every query predicts a mask volume across the clip
# we have no track ids, so the loss matches per frame (on the loss_mask frames) instead of per
# tube like the paper does
class FishVideoMask2Former(nn.Module):
    def __init__(
        self,
        checkpoint="facebook/mask2former-swin-tiny-coco-instance",
        num_frames=5,
        mask_loss="segmentation",
    ):
        super().__init__()
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            checkpoint, id2label={0: "fish"}, label2id={"fish": 0}, ignore_mismatched_sizes=True
        )
        if mask_loss == "projection":
            self.model.criterion = ProjectionMask2FormerLoss(self.model.config, self.model.weight_dict)
        elif mask_loss == "segmentation":
            self.model.criterion = SegmentationMask2FormerLoss(self.model.config, self.model.weight_dict)
        # "rectangle" just keeps the stock Mask2FormerLoss (point sampled bce + dice)

        transformer = self.model.model.transformer_module
        transformer.decoder.mask_predictor = VideoMaskPredictor(transformer.decoder.mask_predictor)

        self.temporal_embedding = nn.Embedding(num_frames, self.model.config.hidden_dim)
        nn.init.zeros_(self.temporal_embedding.weight) # start at zero so it begins as the pretrained image model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(3, 1, 1))

    def _decode(self, clips):
        # pixel decoder runs per frame, then the whole clip goes into the transformer decoder
        # as one long sequence
        batch, frames = clips.shape[:2]
        pixel_values = ((clips - self.mean) / self.std).flatten(0, 1)
        features = self.model.model.pixel_level_module(pixel_values)

        transformer = self.model.model.transformer_module
        temporal = self.temporal_embedding.weight[:frames]
        sequences, positions, sizes = [], [], []
        for i in range(transformer.num_feature_levels):
            scale = features.decoder_hidden_states[i]
            sizes.append(scale.shape[-2:])

            position = transformer.position_embedder(scale.shape, scale.device, scale.dtype, None).flatten(2)
            position = position.view(batch, frames, position.shape[1], -1)
            positions.append(to_sequence(position + temporal[None, :, :, None]))

            projected = (
                transformer.input_projections[i](scale).flatten(2)
                + transformer.level_embed.weight[i][None, :, None]
            )
            sequences.append(to_sequence(projected.view(batch, frames, *projected.shape[1:])))

        mask_features = features.decoder_last_hidden_state
        mask_features = mask_features.view(batch, frames, *mask_features.shape[1:])

        query_embeddings = transformer.queries_embedder.weight.unsqueeze(1).repeat(1, batch, 1)
        query_features = transformer.queries_features.weight.unsqueeze(1).repeat(1, batch, 1)

        decoder_output = transformer.decoder(
            inputs_embeds=query_features,
            multi_stage_positional_embeddings=positions,
            pixel_embeddings=mask_features,
            encoder_hidden_states=sequences,
            query_position_embeddings=query_embeddings,
            feature_size_list=sizes,
            return_dict=True,
        )

        class_logits = tuple(
            self.model.class_predictor(state.transpose(0, 1))
            for state in decoder_output.intermediate_hidden_states
        )
        return class_logits, decoder_output.masks_queries_logits

    def forward(self, clips, boxes=None, masks=None, loss_mask=None):
        # with boxes you get the loss back, without them the raw (class logits, mask volumes)
        class_logits, mask_volumes = self._decode(clips)
        if boxes is None:
            return class_logits[-1], mask_volumes[-1]

        loss_mask = loss_mask.to(clips.device)
        batch_index = loss_mask.nonzero()[:, 0]
        height, width = clips.shape[-2:]

        frame_masks = [volume.transpose(1, 2)[loss_mask] for volume in mask_volumes]
        frame_classes = [logits[batch_index] for logits in class_logits]

        if masks is None:
            masks = [None] * len(boxes)

        mask_labels, class_labels = [], []
        for clip_boxes, clip_masks, clip_mask in zip(boxes, masks, loss_mask):
            # clip_masks is None when the dataset has no per instance masks (use_masks=False),
            # so we fall back to box filled rectangles
            # otherwise it's a per frame list of masks lined up with that frame's boxes
            real_masks = clip_masks if clip_masks is not None else [None] * len(clip_boxes)
            for frame_boxes, frame_real_masks, keep in zip(clip_boxes, real_masks, clip_mask):
                if keep:
                    target = (
                        frame_real_masks.to(clips.device)
                        if frame_real_masks is not None
                        else boxes_to_masks(frame_boxes, height, width).to(clips.device)
                    )
                    mask_labels.append(target)
                    class_labels.append(
                        torch.zeros(len(frame_boxes), dtype=torch.long, device=clips.device)
                    )

        auxiliary = [
            {"masks_queries_logits": masks, "class_queries_logits": classes}
            for masks, classes in zip(frame_masks[:-1], frame_classes[:-1])
        ]
        loss_dict = self.model.get_loss_dict(
            masks_queries_logits=frame_masks[-1],
            class_queries_logits=frame_classes[-1],
            mask_labels=mask_labels,
            class_labels=class_labels,
            auxiliary_predictions=auxiliary,
        )
        return self.model.get_loss(loss_dict)

    @torch.no_grad()
    def predict_center_masks(self, clips, score_threshold=0.5):
        # visualisation hook, the kept queries' masks on each clip's center frame upsampled back
        # to input size. train.py's log_predictions paints these as a color fill and falls back
        # to boxes for models that don't have this
        class_logits, mask_volumes = self.forward(clips)
        scores = class_logits.softmax(-1)[..., 0].cpu()
        mask_probs = mask_volumes.sigmoid().cpu()
        center = clips.shape[1] // 2

        results = []
        for clip_scores, clip_masks in zip(scores, mask_probs):
            masks = clip_masks[clip_scores >= score_threshold][:, center]
            if len(masks):
                masks = F.interpolate(
                    masks[None], size=clips.shape[-2:], mode="bilinear", align_corners=False
                )[0] > 0.5
            results.append(masks)
        return results

    @torch.no_grad()
    def predict(self, clips, score_threshold=0.5):
        # boxes come from the tightest fit around each kept mask, scaled back up to input size
        class_logits, mask_volumes = self.forward(clips)
        scores = class_logits.softmax(-1)[..., 0]
        masks = mask_volumes.sigmoid() > 0.5
        scale_y = clips.shape[-2] / mask_volumes.shape[-2]
        scale_x = clips.shape[-1] / mask_volumes.shape[-1]

        results = []
        for clip_scores, clip_masks in zip(scores, masks):
            keep = clip_scores >= score_threshold
            kept_scores = clip_scores[keep]
            kept_masks = clip_masks[keep]
            frames = []
            for t in range(clip_masks.shape[1]):
                boxes, box_scores = [], []
                for score, mask in zip(kept_scores, kept_masks[:, t]):
                    ys, xs = torch.where(mask)
                    if not len(ys):
                        continue
                    boxes.append(
                        [
                            float(xs.min()) * scale_x,
                            float(ys.min()) * scale_y,
                            (float(xs.max()) + 1) * scale_x,
                            (float(ys.max()) + 1) * scale_y,
                        ]
                    )
                    box_scores.append(float(score))
                frames.append(
                    {
                        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                        "scores": torch.tensor(box_scores, dtype=torch.float32),
                    }
                )
            results.append(frames)
        return results
