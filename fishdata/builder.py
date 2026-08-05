import warnings
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

from datasets.settings import Settings
from fishdata.config import load_config
from fishdata.dataset import ClipDataset

settings = Settings()

SPLIT_SUFFIXES = {
    "train": settings.train_dataset_suffix,
    "val": settings.val_dataset_suffix,
}


def build_dataset(config, split):
    if isinstance(config, (str, Path)):
        config = load_config(config)

    # one ClipDataset per dataset, glued together at the end
    parts = []
    for spec in config.datasets:
        data_dir = config.root / f"{spec.name}{SPLIT_SUFFIXES[split]}"
        if not data_dir.exists():
            warnings.warn(f"{data_dir} not found, skipping {spec.name}")
            continue
        parts.append(
            ClipDataset(
                spec=spec,
                data_dir=data_dir,
                clip=config.clip,
                image_size=config.image_size,
                loss_frames=config.loss_frames,
                split=split,
                seed=config.seed,
            )
        )
    if not parts:
        raise FileNotFoundError(f"no datasets found under {config.root}")
    return ConcatDataset(parts)


def collate_clips(batch):
    # frames are all the same size so they stack, boxes and masks vary per frame
    # and stay as lists
    return {
        "frames": torch.stack([sample["frames"] for sample in batch]),
        "boxes": [sample["boxes"] for sample in batch],
        "masks": [sample["masks"] for sample in batch],
        "labels": [sample["labels"] for sample in batch],
        "loss_mask": torch.stack([sample["loss_mask"] for sample in batch]),
        "offsets": torch.stack([sample["offsets"] for sample in batch]),
        "dataset": [sample["dataset"] for sample in batch],
        "frame_files": [sample["frame_files"] for sample in batch],
    }


def build_dataloader(config, split, batch_size, num_workers=0, shuffle=None):
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        build_dataset(config, split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_clips,
        # keep the workers alive across epochs and evals. respawning them at every
        # mid epoch eval churns shared memory, which counts against the slurm cgroup
        persistent_workers=num_workers > 0,
    )
