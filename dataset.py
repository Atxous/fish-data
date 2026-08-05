import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FishDataset(Dataset):
    def __init__(self, images_dir, ann_file, transform=None):
        self.images_dir = Path(images_dir)
        self.transform = transform
        with open(ann_file) as f:
            coco = json.load(f)
        self.images = coco["images"]
        self.anns_by_img = defaultdict(list)
        for a in coco.get("annotations", []):
            self.anns_by_img[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = Image.open(self.images_dir / info["file_name"]).convert("RGB")

        boxes, labels = [], []
        for a in self.anns_by_img.get(info["id"], []):
            x, y, w, h = a["bbox"]
            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h] # xyxy
                labels.append(0) # single 'fish' class

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image_id": info["id"],
        }

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return img, target


def collate_fn(batch):
    """Keep variable-length targets as lists (images may differ in size)."""
    images, targets = zip(*batch)
    return list(images), list(targets)