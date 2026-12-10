"""E2: Detector Baseline on UCSD Ped2 & ShanghaiTech.

Compare: Convolutional Autoencoder (worst-patch) vs. simple frame differencing.
Measure: Live-computable ROC AUC (plus labelled per-video min-max normalized comparison).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from experiments.common import evaluate_model_live_and_norm, save_json, set_global_seed
from src.capture.datasets import FramePairDataset, load_dataset_clips
from src.config import get_config, resolve_device
from src.model.baseline import FrameDifferencingBaseline
from src.model.cae import build_model
from src.model.scorer import (
    WorstPatchScorer,
    evaluate_anomaly_scores,
    min_max_normalize_per_video,
)
from src.model.trainer import fit_model


def _eval_dataset_e2(
    dataset_name: str,
    cfg: dict[str, Any],
    epochs: int,
    device: str,
) -> dict[str, Any]:
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_global_seed(seed)
    tr_cfg = cfg.get("training", {})
    s_cfg = cfg.get("scorer", {})
    cap_cfg = cfg.get("capture", {})

    batch_size = int(tr_cfg.get("batch_size", 32))
    val_split = float(tr_cfg.get("val_split", 0.15))
    fps = float(cap_cfg.get("fps", 15))
    win_size = int(s_cfg.get("temporal_window_size", 10))
    min_hits = int(s_cfg.get("temporal_min_exceedances", 8))

    train_clips, synth_tr = load_dataset_clips(dataset_name, cfg, split="train")
    test_clips, synth_te = load_dataset_clips(dataset_name, cfg, split="test")

    ds = FramePairDataset(train_clips)
    val_len = max(1, int(len(ds) * val_split))
    train_len = max(1, len(ds) - val_len)
    if train_len + val_len > len(ds):
        val_len = len(ds) - train_len
    gen = torch.Generator().manual_seed(seed)
    tr_ds, va_ds = random_split(ds, [train_len, val_len], generator=gen)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    # 1. Spatiotemporal 2-channel CAE + worst-patch scorer
    model = build_model(cfg).to(device)
    fit_model(model, tr_loader, va_loader, cfg, device=device, epochs=epochs)
    cae_scorer = WorstPatchScorer.from_config(cfg)
    cae_live, cae_clip_scores, flat_labels = evaluate_model_live_and_norm(
        model, test_clips, cae_scorer, cfg, normal_val_loader=va_loader, device=device
    )
    cae_norm_scores = min_max_normalize_per_video(cae_clip_scores)
    cae_norm = evaluate_anomaly_scores(
        cae_norm_scores, flat_labels, fps=fps, window_size=win_size, min_exceedances=min_hits
    )

    # 2. Simple frame-differencing baseline
    fd_baseline = FrameDifferencingBaseline(
        patch_size=int(s_cfg.get("patch_size", 16)),
        patch_stride=int(s_cfg.get("patch_stride", 8)),
        aggregation="mean",
    )
    fd_clip_scores = [fd_baseline.score_batch(c.samples).scores for c in test_clips]
    fd_flat_scores = np.concatenate(fd_clip_scores) if fd_clip_scores else np.empty((0,), dtype=np.float32)
    fd_live = evaluate_anomaly_scores(
        fd_flat_scores, flat_labels, fps=fps, window_size=win_size, min_exceedances=min_hits
    )
    fd_norm_scores = min_max_normalize_per_video(fd_clip_scores)
    fd_norm = evaluate_anomaly_scores(
        fd_norm_scores, flat_labels, fps=fps, window_size=win_size, min_exceedances=min_hits
    )

    return {
        "dataset": dataset_name,
        "used_synthetic_fallback": bool(synth_tr or synth_te),
        "cae_worst_patch": {
            "live_roc_auc": cae_live["roc_auc"],
            "per_video_norm_roc_auc": cae_norm["roc_auc"],
            "live_f1": cae_live["f1"],
            "live_fa_per_hr": cae_live["false_alarms_per_hour"],
        },
        "frame_differencing": {
            "live_roc_auc": fd_live["roc_auc"],
            "per_video_norm_roc_auc": fd_norm["roc_auc"],
            "live_f1": fd_live["f1"],
            "live_fa_per_hr": fd_live["false_alarms_per_hour"],
        },
    }


def run_e2(cfg: dict[str, Any], epochs: int | None = None) -> dict[str, Any]:
    device = resolve_device(cfg.get("project", {}).get("device", "auto"))
    num_epochs = int(epochs if epochs is not None else cfg.get("experiments", {}).get("e1_epochs", 10))

    datasets_out = {}
    for ds_name in ("ucsd_ped2", "shanghaitech"):
        datasets_out[ds_name] = _eval_dataset_e2(ds_name, cfg, num_epochs, device)

    result = {
        "experiment": "E2_detector_baseline",
        "epochs": num_epochs,
        "datasets": datasets_out,
    }
    out = save_json(result, "e2_detector_baseline.json", cfg)
    for ds_name, d in datasets_out.items():
        print(
            f"[E2] {ds_name:12s} | CAE live AUC={d['cae_worst_patch']['live_roc_auc']:.4f} "
            f"(norm={d['cae_worst_patch']['per_video_norm_roc_auc']:.4f}) | "
            f"FrameDiff live AUC={d['frame_differencing']['live_roc_auc']:.4f} "
            f"(norm={d['frame_differencing']['per_video_norm_roc_auc']:.4f})"
        )
    print(f"[E2] Saved -> {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: Detector Baseline on UCSD Ped2 & ShanghaiTech")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_e2(get_config(), epochs=args.epochs)


if __name__ == "__main__":
    main()
