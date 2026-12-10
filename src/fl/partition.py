"""Data partitioning strategies (IID, by-scene, and Dirichlet non-IID) for FL clients."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from src.capture.datasets import ClipData


def partition_clips(
    clips: Sequence[ClipData],
    num_clients: int,
    mode: str = "dirichlet",
    dirichlet_alpha: float = 0.5,
    seed: int = 42,
) -> list[list[ClipData]]:
    """Partition clips across FL clients.

    Args:
        clips: Available training clips.
        num_clients: Number of federated edge nodes.
        mode: ``"iid"``, ``"by_scene"``, or ``"dirichlet"``.
        dirichlet_alpha: Concentration parameter for Dirichlet non-IID split
            (smaller = more heterogeneous across scenes/clips).
        seed: Random seed for reproducibility.

    Returns:
        List of length ``num_clients`` containing each client's ClipData list.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if not clips:
        return [[] for _ in range(num_clients)]

    rng = np.random.default_rng(seed)
    mode_l = mode.lower()

    if mode_l == "iid":
        # Concatenate and split uniformly in frame chunks so every client sees similar distribution
        all_samples = np.concatenate([c.samples for c in clips], axis=0)
        all_labels = np.concatenate([c.labels for c in clips], axis=0)
        perm = rng.permutation(len(all_samples))
        splits = np.array_split(perm, num_clients)
        return [
            [
                ClipData(
                    clip_id=f"iid_client_{cid}",
                    scene_id="mixed",
                    samples=all_samples[idx],
                    labels=all_labels[idx],
                )
            ]
            if len(idx) > 0
            else []
            for cid, idx in enumerate(splits)
        ]

    if mode_l == "by_scene":
        by_scene: dict[str, list[ClipData]] = defaultdict(list)
        for c in clips:
            by_scene[c.scene_id].append(c)
        buckets: list[list[ClipData]] = [[] for _ in range(num_clients)]
        for s_idx, scene_key in enumerate(sorted(by_scene.keys())):
            buckets[s_idx % num_clients].extend(by_scene[scene_key])
        # Ensure no client is empty if there are fewer scenes than clients
        for cid in range(num_clients):
            if not buckets[cid]:
                buckets[cid].append(clips[cid % len(clips)])
        return buckets

    # Dirichlet partitioning over scenes (or clips if only 1 scene)
    by_scene = defaultdict(list)
    for c in clips:
        by_scene[c.scene_id].append(c)
    if len(by_scene) <= 1:
        by_scene = {c.clip_id: [c] for c in clips}

    client_samples: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
    client_labels: list[list[np.ndarray]] = [[] for _ in range(num_clients)]

    for scene_clips in by_scene.values():
        s_samples = np.concatenate([c.samples for c in scene_clips], axis=0)
        s_labels = np.concatenate([c.labels for c in scene_clips], axis=0)
        n = len(s_samples)
        idx = rng.permutation(n)
        proportions = rng.dirichlet(np.full(num_clients, max(1e-3, dirichlet_alpha)))
        cut_points = (np.cumsum(proportions) * n).astype(int)[:-1]
        chunks = np.split(idx, cut_points)
        for cid, chunk in enumerate(chunks):
            if len(chunk) > 0:
                client_samples[cid].append(s_samples[chunk])
                client_labels[cid].append(s_labels[chunk])

    result: list[list[ClipData]] = []
    for cid in range(num_clients):
        if client_samples[cid]:
            merged_x = np.concatenate(client_samples[cid], axis=0)
            merged_y = np.concatenate(client_labels[cid], axis=0)
            result.append(
                [
                    ClipData(
                        clip_id=f"dirichlet_client_{cid}",
                        scene_id=f"client_{cid}",
                        samples=merged_x,
                        labels=merged_y,
                    )
                ]
            )
        else:
            fallback = clips[cid % len(clips)]
            result.append([fallback])
    return result
