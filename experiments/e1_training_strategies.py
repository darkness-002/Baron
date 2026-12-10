"""E1: Training Strategy on Local Scenes.

Compare: Local-only, Centralized (consented dataset), FedAvg, FedAvg with local fine-tuning.
Measure: Live-computable ROC AUC, F1, false alarms per hour.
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
from src.fl.partition import partition_clips
from src.fl.run_simulation import run_federated_training
from src.fl.task import get_parameters, set_parameters
from src.model.cae import build_model
from src.model.scorer import WorstPatchScorer
from src.model.trainer import fit_model, train_one_epoch


def _split_loader(clips, batch_size: int, val_split: float, seed: int):
    ds = FramePairDataset(clips)
    if len(ds) <= 2:
        loader = DataLoader(ds, batch_size=max(1, batch_size), shuffle=True)
        return loader, loader
    val_len = max(1, int(len(ds) * val_split))
    train_len = max(1, len(ds) - val_len)
    if train_len + val_len > len(ds):
        val_len = len(ds) - train_len
    gen = torch.Generator().manual_seed(seed)
    tr_ds, va_ds = random_split(ds, [train_len, val_len], generator=gen)
    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True),
        DataLoader(va_ds, batch_size=batch_size, shuffle=False),
    )


def run_e1(
    cfg: dict[str, Any],
    dataset_name: str = "ucsd_ped2",
    epochs: int | None = None,
    fl_rounds: int | None = None,
) -> dict[str, Any]:
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(cfg.get("project", {}).get("device", "auto"))

    tr_cfg = cfg.get("training", {})
    fl_cfg = cfg.get("federated", {})
    exp_cfg = cfg.get("experiments", {})

    batch_size = int(tr_cfg.get("batch_size", 32))
    val_split = float(tr_cfg.get("val_split", 0.15))
    num_epochs = int(epochs if epochs is not None else exp_cfg.get("e1_epochs", 10))
    rounds = int(fl_rounds if fl_rounds is not None else exp_cfg.get("e1_fl_rounds", 6))
    ft_epochs = int(exp_cfg.get("e1_fine_tune_epochs", tr_cfg.get("fine_tune_epochs", 3)))
    num_clients = max(3, int(fl_cfg.get("num_clients", 3)))

    train_clips, synth_tr = load_dataset_clips(dataset_name, cfg, split="train")
    test_clips, synth_te = load_dataset_clips(dataset_name, cfg, split="test")
    scorer = WorstPatchScorer.from_config(cfg)

    partitions = partition_clips(
        train_clips,
        num_clients=num_clients,
        mode=str(fl_cfg.get("partitioning", "by_scene")),
        dirichlet_alpha=float(fl_cfg.get("dirichlet_alpha", 0.5)),
        seed=seed,
    )

    # 1. Local-only (train one model per local node independently, average across nodes)
    local_metrics_list: list[dict[str, float]] = []
    for cid in range(num_clients):
        set_global_seed(seed + cid)
        tr_loader, va_loader = _split_loader(partitions[cid], batch_size, val_split, seed + cid)
        local_model = build_model(cfg).to(device)
        fit_model(local_model, tr_loader, va_loader, cfg, device=device, epochs=num_epochs)
        m, _, _ = evaluate_model_live_and_norm(
            local_model, test_clips, scorer, cfg, normal_val_loader=va_loader, device=device
        )
        local_metrics_list.append(m)

    local_only = {
        k: float(np.mean([m[k] for m in local_metrics_list]))
        for k in local_metrics_list[0].keys()
    }

    # 2. Centralized (pooled consented dataset)
    set_global_seed(seed)
    cent_tr, cent_va = _split_loader(train_clips, batch_size, val_split, seed)
    cent_model = build_model(cfg).to(device)
    fit_model(cent_model, cent_tr, cent_va, cfg, device=device, epochs=num_epochs)
    centralized, _, _ = evaluate_model_live_and_norm(
        cent_model, test_clips, scorer, cfg, normal_val_loader=cent_va, device=device
    )

    # 3. FedAvg & 4. FedAvg with local fine-tuning
    set_global_seed(seed)
    fl_cfg_override = get_config(
        overrides={
            "federated": {
                "strategy": "fedavg",
                "num_clients": num_clients,
                "num_rounds": rounds,
            }
        }
    )
    fl_res = run_federated_training(
        fl_cfg_override,
        dataset_name=dataset_name,
        num_rounds=rounds,
        num_clients=num_clients,
        fine_tune_epochs=ft_epochs,
    )
    fedavg = fl_res["final_metrics"]
    fedavg_finetuned = fl_res["fine_tuned_metrics"] or fedavg

    strategies = {
        "local_only": local_only,
        "centralized": centralized,
        "fedavg": fedavg,
        "fedavg_finetuned": fedavg_finetuned,
    }

    result = {
        "experiment": "E1_training_strategies",
        "dataset": dataset_name,
        "used_synthetic_fallback": bool(synth_tr or synth_te),
        "num_clients": num_clients,
        "epochs": num_epochs,
        "fl_rounds": rounds,
        "fine_tune_epochs": ft_epochs,
        "strategies": strategies,
    }
    out = save_json(result, "e1_training_strategies.json", cfg)
    for name, m in strategies.items():
        print(
            f"[E1] {name:18s} | ROC-AUC={m.get('roc_auc', 0):.4f} "
            f"F1={m.get('f1', 0):.4f} FA/hr={m.get('false_alarms_per_hour', 0):.2f}"
        )
    print(f"[E1] Saved -> {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: Training Strategies on Local Scenes")
    parser.add_argument("--dataset", type=str, default="ucsd_ped2")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    args = parser.parse_args()
    run_e1(get_config(), dataset_name=args.dataset, epochs=args.epochs, fl_rounds=args.rounds)


if __name__ == "__main__":
    main()
