from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ClipConfig:
    frames_before: int = 0 # frames taken before the center one
    frames_after: int = 0 # and after
    stride: int = 1 # 2 means every other frame, so the same window covers twice the time

    @property
    def length(self):
        return self.frames_before + self.frames_after + 1


@dataclass
class DatasetSpec:
    name: str
    modality: str = "image" # "image" or "video", video is what turns on clip grouping
    num_samples: object = None # an int, or {split: int}, or None for everything
    frame_pattern: str = None # regex with "video" and "order" groups, see grouping.py
    augmentations: list = field(default_factory=list)
    use_masks: bool = False

    def num_samples_for(self, split):
        if isinstance(self.num_samples, dict):
            return self.num_samples.get(split)
        return self.num_samples


@dataclass
class DataConfig:
    root: Path
    image_size: tuple # (height, width) every frame gets resized to
    clip: ClipConfig
    datasets: list
    loss_frames: str = "annotated" # "annotated" or "center", see ClipDataset._loss_mask
    seed: int = 42


def load_config(path):
    with open(path) as f:
        raw = yaml.safe_load(f)

    # per dataset settings win over the defaults block
    defaults = raw.get("defaults", {})
    datasets = [
        DatasetSpec(name=name, **{**defaults, **(overrides or {})})
        for name, overrides in raw["datasets"].items()
    ]

    return DataConfig(
        root=Path(raw["root"]),
        image_size=tuple(raw["image_size"]),
        clip=ClipConfig(**raw.get("clip", {})),
        datasets=datasets,
        loss_frames=raw.get("loss_frames", "annotated"),
        seed=raw.get("seed", 42),
    )
