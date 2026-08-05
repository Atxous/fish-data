import math
import random

import cv2
import torch
import torch.nn.functional as F


class Resize:
    def __init__(self, height, width):
        self.height = height
        self.width = width

    def __call__(self, image, boxes, masks=None):
        height, width = image.shape[:2]
        image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        # boxes move with the image, so scale them by the same factors
        if len(boxes):
            scale = torch.tensor(
                [self.width / width, self.height / height] * 2, dtype=torch.float32
            )
            boxes = boxes * scale
        if masks is not None and len(masks):
            # nearest, anything smoother would give us non binary masks
            masks = F.interpolate(masks[None], size=(self.height, self.width), mode="nearest")[0]
        return image, boxes, masks


# the flips get rolled once and then applied to the whole clip, same as the crop
# and the rotation below
class HorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
        self.description = None # what the transform did last call, handy for previews

    def __call__(self, frames, boxes, masks=None):
        if random.random() >= self.p:
            self.description = None
            return frames, boxes, masks
        self.description = "hflip"
        frames = torch.flip(frames, dims=[-1])
        boxes = [_flip_boxes(b, axis=0, size=frames.shape[-1]) for b in boxes]
        if masks is not None:
            masks = [m.flip(dims=[-1]) for m in masks]
        return frames, boxes, masks


class VerticalFlip:
    def __init__(self, p=0.5):
        self.p = p
        self.description = None

    def __call__(self, frames, boxes, masks=None):
        if random.random() >= self.p:
            self.description = None
            return frames, boxes, masks
        self.description = "vflip"
        frames = torch.flip(frames, dims=[-2])
        boxes = [_flip_boxes(b, axis=1, size=frames.shape[-2]) for b in boxes]
        if masks is not None:
            masks = [m.flip(dims=[-2]) for m in masks]
        return frames, boxes, masks


def _flip_boxes(boxes, axis, size):
    # axis 0 is x, axis 1 is y. the two corners swap places when the frame flips
    if not len(boxes):
        return boxes
    flipped = boxes.clone()
    flipped[:, axis] = size - boxes[:, axis + 2]
    flipped[:, axis + 2] = size - boxes[:, axis]
    return flipped


# crop a random window and resize it back up to the input size, so the clip shape
# never changes. the window is sampled once and reused for the whole clip so the
# frames stay aligned
class RandomResizedCrop:

    def __init__(self, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3), p=1.0, min_visibility=0.25):
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)
        self.p = p
        self.min_visibility = min_visibility
        self.description = None

    def _window(self, height, width):
        area = height * width
        # sample in log space so the aspect ratio is symmetric around 1
        log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
        for _ in range(10): # tries before we give up on the sampled shape
            target = random.uniform(*self.scale) * area
            aspect = math.exp(random.uniform(*log_ratio))
            crop_width = int(round(math.sqrt(target * aspect)))
            crop_height = int(round(math.sqrt(target / aspect)))
            if 0 < crop_width <= width and 0 < crop_height <= height:
                x = random.randint(0, width - crop_width)
                y = random.randint(0, height - crop_height)
                return x, y, crop_width, crop_height
        # nothing we sampled fit, fall back to the biggest centered square
        side = min(height, width)
        return (width - side) // 2, (height - side) // 2, side, side

    def __call__(self, frames, boxes, masks=None):
        if random.random() >= self.p:
            self.description = None
            return frames, boxes, masks
        height, width = frames.shape[-2:]
        x, y, crop_width, crop_height = self._window(height, width)
        self.description = f"crop {crop_width}x{crop_height} at ({x},{y})"
        frames = frames[..., y : y + crop_height, x : x + crop_width]
        frames = F.interpolate(frames, size=(height, width), mode="bilinear", align_corners=False)

        offset = torch.tensor([x, y] * 2, dtype=torch.float32)
        scale = torch.tensor([width / crop_width, height / crop_height] * 2, dtype=torch.float32)
        bound = torch.tensor([width, height] * 2, dtype=torch.float32)

        cropped_boxes, cropped_masks = [], []
        for t, frame_boxes in enumerate(boxes):
            # move the boxes into the window, then cut off whatever hangs outside it
            moved = (frame_boxes - offset) * scale
            clipped = torch.min(moved, bound).clamp(min=0)
            box_width = (clipped[:, 2] - clipped[:, 0]).clamp(min=0)
            box_height = (clipped[:, 3] - clipped[:, 1]).clamp(min=0)
            full = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
            # how much of the original box is left, drop a fish once too little of it
            # is in frame to be worth calling a positive
            visible = box_width * box_height / full.clamp(min=1e-6)
            keep = (visible >= self.min_visibility) & (box_width > 0) & (box_height > 0)
            cropped_boxes.append(clipped[keep])
            if masks is not None:
                frame_masks = masks[t][..., y : y + crop_height, x : x + crop_width]
                if len(frame_masks):
                    frame_masks = F.interpolate(
                        frame_masks[None], size=(height, width), mode="nearest"
                    )[0]
                else:
                    frame_masks = frame_masks.new_zeros((0, height, width))
                cropped_masks.append(frame_masks[keep])
        return frames, cropped_boxes, cropped_masks if masks is not None else None


# turn the whole clip by a multiple of 90 degrees, rolled once per clip
class Rotate90:

    def __init__(self, p=1.0, choices=(0, 1, 2, 3)): # quarter turns to pick from
        self.p = p
        self.choices = list(choices)
        self.description = None

    def __call__(self, frames, boxes, masks=None):
        if random.random() >= self.p:
            self.description = None
            return frames, boxes, masks
        k = random.choice(self.choices) % 4
        if k == 0:
            self.description = None
            return frames, boxes, masks
        self.description = f"rotate90 k={k}"
        height, width = frames.shape[-2:]
        frames = torch.rot90(frames, k, dims=(-2, -1))
        # do it one turn at a time. the width going into each turn is the height of
        # the last one, since every turn swaps the two axes
        for _ in range(k):
            boxes = [_rot90_boxes(b, width) for b in boxes]
            height, width = width, height
        if masks is not None:
            masks = [torch.rot90(m, k, dims=(-2, -1)) for m in masks]
        return frames, boxes, masks


def _rot90_boxes(boxes, width):
    # one counter clockwise turn, (x, y) -> (y, width - x)
    if not len(boxes):
        return boxes
    corners_x = boxes[:, [0, 2]]
    corners_y = boxes[:, [1, 3]]
    x = corners_y
    y = width - corners_x
    return torch.stack([x.amin(1), y.amin(1), x.amax(1), y.amax(1)], dim=1)


class ColorJitter:
    def __init__(self, brightness=0.2, contrast=0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.description = None

    def __call__(self, frames, boxes, masks=None):
        b = 1 + random.uniform(-self.brightness, self.brightness)
        c = 1 + random.uniform(-self.contrast, self.contrast)
        self.description = f"jitter b={b:.2f} c={c:.2f}"
        # per frame mean, contrast pulls pixels towards it or pushes them away
        mean = frames.mean(dim=(-2, -1), keepdim=True)
        frames = ((frames * b - mean) * c + mean).clamp(0, 1)
        return frames, boxes, masks


# names the data config uses in its augmentations list
AUGMENTATIONS = {
    "hflip": HorizontalFlip,
    "vflip": VerticalFlip,
    "random_resized_crop": RandomResizedCrop,
    "rotate90": Rotate90,
    "color_jitter": ColorJitter,
}


def build_augmentations(specs):
    augmentations = []
    for spec in specs:
        params = dict(spec)
        name = params.pop("name")
        augmentations.append(AUGMENTATIONS[name](**params))
    return augmentations
