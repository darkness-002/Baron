"""Shared FL task utilities: weight serialization and per-partition DataLoaders."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.capture.datasets import FramePairDataset, load_dataset_clips
from src.fl.partition import partition_clips
from src.model.cae import ConvAutoencoder2Ch


def get_parameters(model: ConvAutoencoder2Ch) -> list[np.ndarray]:
    """Extract model parameters as ordered NumPy arrays."""
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: ConvAutoencoder2Ch, parameters: list[np.ndarray]) -> None:
    """Load ordered NumPy arrays back into the PyTorch model state_dict."""
    keys = list(model.state_dict().keys())
    if len(keys) != len(parameters):
        raise ValueError(
            f"Parameter count mismatch: model has {len(keys)}, got {len(parameters)}"
        )
    state_dict = OrderedDict(
        {k: torch.tensor(v) for k, v in zip(keys, parameters)}
    )
    model.load_state_dict(state_dict, strict=True)


def load_partition_dataloaders(
    partition_id: int,
    num_partitions: int,
    cfg: dict[str, Any],
    dataset_name: str = "ucsd_ped2",
) -> tuple[DataLoader, DataLoader]:
    """Load train and validation DataLoaders for a given FL client partition."""
    fl_cfg = cfg.get("federated", {})
    tr_cfg = cfg.get("training", {})
    seed = int(cfg.get("project", {}).get("seed", 42))

    clips, _ = load_dataset_clips(dataset_name, cfg, split="train")
    partitions = partition_clips(
        clips,
        num_clients=num_partitions,
        mode=str(fl_cfg.get("partitioning", "dirichlet")),
        dirichlet_alpha=float(fl_cfg.get("dirichlet_alpha", 0.5)),
        seed=seed,
    )
    client_clips = partitions[partition_id % len(partitions)]
    full_ds = FramePairDataset(client_clips)

    batch_size = int(tr_cfg.get("batch_size", 32))
    val_split = float(tr_cfg.get("val_split", 0.15))

    if len(full_ds) <= 2:
        loader = DataLoader(full_ds, batch_size=max(1, batch_size), shuffle=True)
        return loader, loader

    val_len = max(1, int(len(full_ds) * val_split))
    train_len = max(1, len(full_ds) - val_len)
    if train_len + val_len > len(full_ds):
        val_len = len(full_ds) - train_len

    generator = torch.Generator().manual_seed(seed + partition_id)
    train_ds, val_ds = random_split(full_ds, [train_len, val_len], generator=generator)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(tr_cfg.get("num_workers", 0)),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(tr_cfg.get("num_workers", 0)),
    )
    return train_loader, val_loader
