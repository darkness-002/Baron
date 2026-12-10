"""E4: Cold-Start Adaptation on Unseen Local Scene.

Compare: Global-model initialization vs. training from scratch.
Measure: Local epochs required to reach 95% of the scratch model's final AUC.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from experiments.common import evaluate_model_live_and_norm, save_json, set_global_seed
from src.capture.datasets import FramePairDataset, generate_synthetic_clips, load_dataset_clips
from src.config import get_config, resolve_device
from src.fl.run_simulation import run_federated_training
from src.fl.task import get_parameters, set_parameters
from src.model.cae import build_model
from src.model.scorer import WorstPatchScorer
from src.model.trainer import train_one_epoch


def _epochs_to_target(curve: list[float], target_auc: float) -> int | None:
    for idx, val in enumerate(curve, start=1):
        if not np.isnan(val) and val >= target_auc:
            return idx
    return None


def run_e4(
    cfg: dict[str, Any],
    dataset_name: str = "ucsd_ped2",
    max_epochs: int | None = None,
) -> dict[str, Any]:
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(cfg.get("project", {}).get("device", "auto"))

    tr_cfg = cfg.get("training", {})
    exp_cfg = cfg.get("experiments", {})
    m_cfg = cfg.get("model", {})

    num_epochs = int(max_epochs if max_epochs is not None else exp_cfg.get("e4_max_epochs", 15))
    batch_size = int(tr_cfg.get("batch_size", 32))
    lr = float(tr_cfg.get("learning_rate", 1e-3))
    wd = float(tr_cfg.get("weight_decay", 1e-5))
    loss_type = str(m_cfg.get("loss", "mse"))
    scorer = WorstPatchScorer.from_config(cfg)

    # Pre-train federated global model on existing nodes
    fl_res = run_federated_training(cfg, dataset_name=dataset_name, num_rounds=4, num_clients=3)
    global_weights = get_parameters(fl_res["global_model"])

    # Held-out / cold-start unseen local node dataset
    train_clips, used_synth = load_dataset_clips(dataset_name, cfg, split="train")
    test_clips, _ = load_dataset_clips(dataset_name, cfg, split="test")
    if used_synth:
        cold_train = generate_synthetic_clips(split="train", num_clips=2, frames_per_clip=50, seed=seed + 500)
        cold_test = generate_synthetic_clips(split="test", num_clips=2, frames_per_clip=50, seed=seed + 500)
    else:
        cold_train = train_clips[-max(1, len(train_clips) // 4) :]
        cold_test = test_clips[-max(1, len(test_clips) // 4) :]

    ds = FramePairDataset(cold_train)
    val_len = max(1, int(len(ds) * 0.2))
    tr_len = max(1, len(ds) - val_len)
    if tr_len + val_len > len(ds):
        val_len = len(ds) - tr_len
    tr_ds, va_ds = random_split(ds, [tr_len, val_len], generator=torch.Generator().manual_seed(seed))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    def _run_trajectory(init_weights: list[np.ndarray] | None) -> list[float]:
        set_global_seed(seed)
        model = build_model(cfg).to(device)
        if init_weights is not None:
            set_parameters(model, init_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        aucs: list[float] = []
        for _epoch in range(1, num_epochs + 1):
            train_one_epoch(model, tr_loader, optimizer, device=device, loss_type=loss_type)
            m, _, _ = evaluate_model_live_and_norm(
                model, cold_test, scorer, cfg, normal_val_loader=va_loader, device=device
            )
            aucs.append(float(m["roc_auc"]))
        return aucs

    scratch_aucs = _run_trajectory(None)
    global_init_aucs = _run_trajectory(global_weights)

    scratch_final = scratch_aucs[-1] if scratch_aucs else 0.0
    target_95 = 0.95 * scratch_final
    ep_scratch = _epochs_to_target(scratch_aucs, target_95)
    ep_global = _epochs_to_target(global_init_aucs, target_95)

    reduction_pct = (
        ((ep_scratch - ep_global) / float(ep_scratch)) * 100.0
        if (ep_scratch is not None and ep_global is not None and ep_scratch > 0)
        else None
    )

    result = {
        "experiment": "E4_cold_start_adaptation",
        "dataset": dataset_name,
        "max_epochs": num_epochs,
        "scratch_final_auc": scratch_final,
        "target_95pct_auc": target_95,
        "epochs_to_95pct": {
            "from_scratch": ep_scratch,
            "global_init": ep_global,
            "epoch_reduction_pct": reduction_pct,
        },
        "auc_curves": {
            "from_scratch": scratch_aucs,
            "global_init": global_init_aucs,
        },
    }
    out = save_json(result, "e4_cold_start_adaptation.json", cfg)
    print(
        f"[E4] Saved -> {out} | Target 95% AUC={target_95:.4f} | "
        f"Scratch={ep_scratch} ep vs GlobalInit={ep_global} ep"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E4: Cold-Start Adaptation")
    parser.add_argument("--dataset", type=str, default="ucsd_ped2")
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()
    run_e4(get_config(), dataset_name=args.dataset, max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
