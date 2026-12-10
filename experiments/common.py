"""Shared utilities for Baron E1–E6 experiment scripts."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.capture.datasets import ClipData
from src.config import resolve_path
from src.model.cae import ConvAutoencoder2Ch
from src.model.scorer import (
    WorstPatchScorer,
    calibrate_percentile_threshold,
    evaluate_anomaly_scores,
)
from src.model.trainer import predict_reconstructions


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: dict[str, Any], filename: str, cfg: dict[str, Any]) -> Path:
    results_dir = resolve_path(cfg.get("paths", {}).get("results_dir", "artifacts/results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / filename
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return out_path


def load_json(filename: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    results_dir = resolve_path(cfg.get("paths", {}).get("results_dir", "artifacts/results"))
    path = results_dir / filename
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def evaluate_model_live_and_norm(
    model: ConvAutoencoder2Ch,
    test_clips: Sequence[ClipData],
    scorer: WorstPatchScorer,
    cfg: dict[str, Any],
    normal_val_loader: DataLoader | None = None,
    device: str = "cpu",
) -> tuple[dict[str, float], list[np.ndarray], np.ndarray]:
    """Evaluate model with live-computable per-node percentile threshold & M-of-N trigger."""
    s_cfg = cfg.get("scorer", {})
    tr_cfg = cfg.get("training", {})
    cap_cfg = cfg.get("capture", {})

    batch_size = int(tr_cfg.get("batch_size", 32))
    fps = float(cap_cfg.get("fps", 15))
    pct = float(s_cfg.get("threshold_percentile", 99.0))
    win_size = int(s_cfg.get("temporal_window_size", 10))
    min_hits = int(s_cfg.get("temporal_min_exceedances", 8))

    threshold: float | None = None
    if normal_val_loader is not None:
        val_batches = [x.numpy() for x, _ in normal_val_loader]
        if val_batches:
            val_arr = np.concatenate(val_batches, axis=0)
            val_recon = predict_reconstructions(model, val_arr, batch_size=batch_size, device=device)
            val_scores = scorer.score_batch(val_arr, val_recon).scores
            threshold = calibrate_percentile_threshold(val_scores, percentile=pct)

    per_clip_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for clip in test_clips:
        recon = predict_reconstructions(model, clip.samples, batch_size=batch_size, device=device)
        res = scorer.score_batch(clip.samples, recon)
        per_clip_scores.append(res.scores)
        all_labels.append(clip.labels)

    flat_scores = np.concatenate(per_clip_scores) if per_clip_scores else np.empty((0,), dtype=np.float32)
    flat_labels = np.concatenate(all_labels) if all_labels else np.empty((0,), dtype=np.int64)
    metrics = evaluate_anomaly_scores(
        flat_scores,
        flat_labels,
        threshold=threshold,
        fps=fps,
        window_size=win_size,
        min_exceedances=min_hits,
    )
    return metrics, per_clip_scores, flat_labels
