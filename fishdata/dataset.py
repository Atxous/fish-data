import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.settings import Settings
from fishdata.grouping import frame_key
from fishdata.transforms import Resize, build_augmentations

import matplotlib.pyplot as plt

settings = Settings()


def _polygons_to_mask(polygons, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        points = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [points], 1)
    return mask


def _box_to_mask(box, height, width):
    # fallback for annotations that never got a polygon, the box becomes the mask
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1 = min(max(x1, 0), width - 1)
    y1 = min(max(y1, 0), height - 1)
    mask[y1 : max(min(y2, height), y1 + 1), x1 : max(min(x2, width), x1 + 1)] = 1
    return mask

# quick look at one sample, every frame of the clip with its boxes on top
def visualize_data(data):
    frames = data['frames']
    boxes = data['boxes']
    num_frames = frames.shape[0]

    # frame numbering is relative to the clip center
    fig, axes = plt.subplots(1, num_frames, figsize=(num_frames * 3, 3))
    for i in range(num_frames):
        frame = frames[i].permute(1, 2, 0).numpy()
        axes[i].imshow(frame)
        axes[i].set_title(f"Frame {i - (num_frames // 2)}")
        axes[i].axis('off')

        for box in boxes[i]:
            x1, y1, x2, y2 = box
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor='r', facecolor='none')
            axes[i].add_patch(rect)
            axes[i].text(x1, y1 - 5, 'fish', color='black', fontsize=12)
    plt.tight_layout()
    plt.show()


# one processed coco dataset served as fixed length clips. every annotated frame
# becomes a sample with a window of frames around it, clamped at the video edges.
# image datasets are just videos that are one frame long
class ClipDataset(Dataset):

    def __init__(self, spec, data_dir, clip, image_size, loss_frames, split, seed):
        self.spec = spec
        self.clip = clip
        self.loss_frames = loss_frames
        self.images_dir = data_dir / settings.images_folder_name
        self.resize = Resize(*image_size)
        self.augmentations = build_augmentations(spec.augmentations) if split == "train" else []

        with open(data_dir / settings.coco_file_name) as f:
            coco = json.load(f)

        id_to_name = {image["id"]: Path(image["file_name"]).name for image in coco["images"]}

        boxes = {}
        # keep the raw polygons and rasterize them in _load_frame when a frame is
        # actually read. dense (instances, H, W) masks for a whole split blow up memory
        self.segmentations = {} if self.spec.use_masks else None
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            name = id_to_name[ann["image_id"]]
            boxes.setdefault(name, []).append([x, y, x + w, y + h])
            if self.spec.use_masks:
                self.segmentations.setdefault(name, []).append(ann.get("segmentation"))
        self.boxes = {name: torch.tensor(b, dtype=torch.float32) for name, b in boxes.items()}

        self.videos = self._group_frames(coco["images"])
        # seeded per dataset and split, so the same clips come back every run
        rng = random.Random(f"{seed}:{spec.name}:{split}")
        self.index = _sample(self._center_frames(), spec.num_samples_for(split), rng)

    @staticmethod
    def _build_masks(polygons_per_instance, boxes_per_instance, height, width):
        if not polygons_per_instance:
            return torch.zeros((0, height, width), dtype=torch.float32)
        masks = [
            _polygons_to_mask(polygons, height, width)
            if polygons
            else _box_to_mask(box, height, width)
            for polygons, box in zip(polygons_per_instance, boxes_per_instance)
        ]
        return torch.from_numpy(np.stack(masks)).float()

    def _group_frames(self, images):
        # an image dataset is a bunch of one frame videos
        if self.spec.modality != "video":
            return [[Path(image["file_name"]).name] for image in images]
        videos = {}
        for image in images:
            file_name = Path(image["file_name"]).name
            video, order = frame_key(Path(file_name).stem, self.spec.frame_pattern)
            videos.setdefault(video, []).append((order, file_name))
        return [[file_name for _, file_name in sorted(frames)] for frames in videos.values()]

    def _center_frames(self):
        # video frames without boxes are still loaded as context, they just never
        # get to be the center of a clip
        centers = []
        for video_idx, frames in enumerate(self.videos):
            for frame_idx, file_name in enumerate(frames):
                if self.spec.modality != "video" or file_name in self.boxes:
                    centers.append((video_idx, frame_idx))
        return centers

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        video_idx, center = self.index[i]
        frames = self.videos[video_idx]
        offsets = range(
            -self.clip.frames_before * self.clip.stride,
            self.clip.frames_after * self.clip.stride + 1,
            self.clip.stride,
        )
        # clamp at the ends of the video, so short videos repeat their edge frames
        source = [min(max(center + offset, 0), len(frames) - 1) for offset in offsets]

        images, boxes, masks = [], [], []
        for idx in source:
            image, frame_boxes, frame_masks = self._load_frame(frames[idx])
            images.append(image)
            boxes.append(frame_boxes)
            masks.append(frame_masks)
        if self.segmentations is None:
            masks = None

        clip = torch.stack(images)
        # the augmentations run on the whole clip at once so the frames stay aligned
        for augmentation in self.augmentations:
            clip, boxes, masks = augmentation(clip, boxes, masks)

        return {
            "frames": clip,
            "boxes": boxes,
            "masks": masks,
            "labels": [torch.ones(len(b), dtype=torch.long) for b in boxes],
            "loss_mask": self._loss_mask(frames, source),
            "offsets": torch.tensor([idx - center for idx in source]),
            "dataset": self.spec.name,
            "frame_files": [frames[idx] for idx in source],
        }

    def _load_frame(self, file_name):
        image = cv2.imread(str(self.images_dir / file_name))
        if image is None:
            raise FileNotFoundError(self.images_dir / file_name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes = self.boxes.get(file_name, torch.zeros((0, 4)))
        frame_masks = None
        if self.segmentations is not None:
            height, width = image.shape[:2]
            frame_masks = self._build_masks(
                self.segmentations.get(file_name, []), boxes, height, width
            )
        image, boxes, frame_masks = self.resize(image, boxes, frame_masks)
        # HWC uint8 -> CHW float in [0,1]
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255, boxes, frame_masks

    def _loss_mask(self, frames, source):
        # which frames of the clip the loss is allowed to look at
        center_pos = self.clip.frames_before
        mask = torch.zeros(len(source), dtype=torch.bool)
        if self.loss_frames == "center" or self.spec.modality != "video":
            mask[center_pos] = True
            return mask
        # clamping can repeat a frame at the edges, keep the copy nearest the center
        best = {}
        for pos, idx in enumerate(source):
            if frames[idx] not in self.boxes:
                continue
            if idx not in best or abs(pos - center_pos) < abs(best[idx] - center_pos):
                best[idx] = pos
        mask[list(best.values())] = True
        return mask


def _sample(centers, num_samples, rng):
    if num_samples is None or num_samples == len(centers):
        return centers
    if num_samples < len(centers):
        return rng.sample(centers, num_samples)
    # asking for more than we have, so repeat the whole thing and top it up
    repeats, remainder = divmod(num_samples, len(centers))
    return centers * repeats + rng.sample(centers, remainder)
