"""Federated Learning runner supporting Flower simulation, TLS byte accounting, and fine-tuning."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.capture.datasets import ClipData, FramePairDataset, load_dataset_clips
from src.config import get_config, resolve_device, resolve_path
from src.fl.task import get_parameters, load_partition_dataloaders, set_parameters
from src.model.cae import ConvAutoencoder2Ch, build_model
from src.model.onnx_export import export_to_onnx
from src.model.scorer import (
    WorstPatchScorer,
    calibrate_percentile_threshold,
    evaluate_anomaly_scores,
)
from src.model.trainer import evaluate_reconstruction_loss, predict_reconstructions, train_one_epoch


def measure_parameter_bytes(params: list[np.ndarray]) -> int:
    """Measure exact serialized NumPy payload bytes (mirrors Flower Parameters serialization)."""
    buf = io.BytesIO()
    for arr in params:
        np.save(buf, arr, allow_pickle=False)
    return buf.tell()


def run_federated_training(
    cfg: dict[str, Any],
    dataset_name: str = "ucsd_ped2",
    num_rounds: int | None = None,
    num_clients: int | None = None,
    use_flower_sim: bool = False,
    fine_tune_epochs: int = 0,
    checkpoint_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run federated training (FedAvg, FedProx, or FedAvg + local fine-tuning).

    Tracks per-round metrics, serialized FL traffic bytes, and local round training times.
    """
    fl_cfg = cfg.get("federated", {})
    tr_cfg = cfg.get("training", {})
    m_cfg = cfg.get("model", {})
    s_cfg = cfg.get("scorer", {})
    cap_cfg = cfg.get("capture", {})
    paths_cfg = cfg.get("paths", {})

    rounds = int(num_rounds if num_rounds is not None else fl_cfg.get("num_rounds", 10))
    clients = int(num_clients if num_clients is not None else fl_cfg.get("num_clients", 3))
    local_epochs = int(fl_cfg.get("local_epochs", 2))
    lr = float(tr_cfg.get("learning_rate", 1e-3))
    ft_lr = float(tr_cfg.get("fine_tune_lr", 5e-4))
    wd = float(tr_cfg.get("weight_decay", 1e-5))
    loss_type = str(m_cfg.get("loss", "mse"))
    strategy = str(fl_cfg.get("strategy", "fedavg")).lower()
    proximal_mu = float(fl_cfg.get("proximal_mu", 0.01))
    device = resolve_device(cfg.get("project", {}).get("device", "auto"))

    fps = float(cap_cfg.get("fps", 15))
    win_size = int(s_cfg.get("temporal_window_size", 10))
    min_hits = int(s_cfg.get("temporal_min_exceedances", 8))
    pct = float(s_cfg.get("threshold_percentile", 99.0))
    batch_size = int(tr_cfg.get("batch_size", 32))

    ckpt_out = Path(
        checkpoint_path
        or resolve_path(
            Path(paths_cfg.get("checkpoints_dir", "artifacts/checkpoints")) / "global_cae.pt",
            ensure_parent=True,
        )
    )
    onnx_out = Path(
        onnx_path
        or resolve_path(
            Path(paths_cfg.get("onnx_dir", "artifacts/onnx"))
            / m_cfg.get("onnx_filename", "baron_cae.onnx"),
            ensure_parent=True,
        )
    )

    if use_flower_sim:
        from flwr.simulation import run_simulation
        from src.fl.client_app import app as client_app
        from src.fl.server_app import app as server_app

        run_simulation(
            server_app=server_app,
            client_app=client_app,
            num_supernodes=clients,
            backend_config={"client_resources": fl_cfg.get("client_resources", {"num_cpus": 2, "num_gpus": 0.0})},
        )

    global_model = build_model(cfg).to(device)
    client_loaders = [
        load_partition_dataloaders(cid, clients, cfg, dataset_name=dataset_name)
        for cid in range(clients)
    ]
    test_clips, used_synth = load_dataset_clips(dataset_name, cfg, split="test")
    scorer = WorstPatchScorer.from_config(cfg)

    history: list[dict[str, float]] = []
    round_times_s: list[float] = []
    total_bytes_exchanged = 0

    for rnd in range(1, rounds + 1):
        global_weights = get_parameters(global_model)
        payload_bytes_per_model = measure_parameter_bytes(global_weights)
        client_updates: list[tuple[list[np.ndarray], int, float, float]] = []
        client_round_times: list[float] = []

        for cid in range(clients):
            train_loader, val_loader = client_loaders[cid]
            local_model = build_model(cfg).to(device)
            set_parameters(local_model, global_weights)

            global_params = (
                [p.detach().clone() for p in local_model.parameters()]
                if strategy == "fedprox" and proximal_mu > 0.0
                else None
            )
            optimizer = torch.optim.Adam(local_model.parameters(), lr=lr, weight_decay=wd)

            t0 = time.perf_counter()
            tr_loss = 0.0
            for _ in range(local_epochs):
                tr_loss = train_one_epoch(
                    local_model,
                    train_loader,
                    optimizer,
                    device=device,
                    loss_type=loss_type,
                    global_params=global_params,
                    proximal_mu=proximal_mu if global_params is not None else 0.0,
                )
            client_round_times.append(time.perf_counter() - t0)

            va_loss = evaluate_reconstruction_loss(
                local_model, val_loader, device=device, loss_type=loss_type
            )
            updated_weights = get_parameters(local_model)
            client_updates.append(
                (updated_weights, len(train_loader.dataset), tr_loss, va_loss)
            )
            # Server -> Client + Client -> Server parameter exchange
            total_bytes_exchanged += payload_bytes_per_model + measure_parameter_bytes(updated_weights)

        round_times_s.append(float(np.mean(client_round_times)))

        total_n = sum(n for _, n, _, _ in client_updates)
        agg_weights: list[np.ndarray] = []
        for layer_idx in range(len(global_weights)):
            layer_sum = sum(
                (n / max(1, total_n)) * weights[layer_idx].astype(np.float64)
                for weights, n, _, _ in client_updates
            )
            agg_weights.append(layer_sum.astype(global_weights[layer_idx].dtype))
        set_parameters(global_model, agg_weights)

        avg_tr = sum(n * tr for _, n, tr, _ in client_updates) / max(1, total_n)
        avg_va = sum(n * va for _, n, _, va in client_updates) / max(1, total_n)

        metrics = _evaluate_model_with_calibration(
            global_model,
            client_loaders[0][1],
            test_clips,
            scorer,
            batch_size=batch_size,
            device=device,
            percentile=pct,
            fps=fps,
            win_size=win_size,
            min_hits=min_hits,
        )
        history.append(
            {
                "round": float(rnd),
                "train_loss": float(avg_tr),
                "val_loss": float(avg_va),
                "round_train_time_s": round_times_s[-1],
                **metrics,
            }
        )

    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(global_model.state_dict(), ckpt_out)
    export_to_onnx(global_model, onnx_out, cfg, verify=True)

    fine_tuned_metrics: dict[str, float] | None = None
    if fine_tune_epochs > 0:
        ft_scores_list, ft_labels_list = [], []
        # Fine-tune per node and evaluate average performance
        node_metrics: list[dict[str, float]] = []
        for cid in range(clients):
            train_loader, val_loader = client_loaders[cid]
            ft_model = build_model(cfg).to(device)
            set_parameters(ft_model, get_parameters(global_model))
            opt = torch.optim.Adam(ft_model.parameters(), lr=ft_lr, weight_decay=wd)
            for _ in range(fine_tune_epochs):
                train_one_epoch(ft_model, train_loader, opt, device=device, loss_type=loss_type)
            m = _evaluate_model_with_calibration(
                ft_model,
                val_loader,
                test_clips,
                scorer,
                batch_size=batch_size,
                device=device,
                percentile=pct,
                fps=fps,
                win_size=win_size,
                min_hits=min_hits,
            )
            node_metrics.append(m)
        _ = (ft_scores_list, ft_labels_list)
        fine_tuned_metrics = {
            k: float(np.mean([nm[k] for nm in node_metrics]))
            for k in node_metrics[0].keys()
        }

    return {
        "dataset": dataset_name,
        "used_synthetic_fallback": used_synth,
        "strategy": strategy,
        "num_clients": clients,
        "num_rounds": rounds,
        "total_fl_bytes": total_bytes_exchanged,
        "mean_round_train_time_s": float(np.mean(round_times_s)) if round_times_s else 0.0,
        "checkpoint_path": str(ckpt_out),
        "onnx_path": str(onnx_out),
        "history": history,
        "final_metrics": history[-1] if history else {},
        "fine_tuned_metrics": fine_tuned_metrics,
        "global_model": global_model,
    }


def _evaluate_model_with_calibration(
    model: ConvAutoencoder2Ch,
    normal_val_loader: DataLoader,
    test_clips: list[ClipData],
    scorer: WorstPatchScorer,
    batch_size: int,
    device: str,
    percentile: float,
    fps: float,
    win_size: int,
    min_hits: int,
) -> dict[str, float]:
    val_batches = [x.numpy() for x, _ in normal_val_loader]
    threshold = None
    if val_batches:
        val_arr = np.concatenate(val_batches, axis=0)
        val_recon = predict_reconstructions(model, val_arr, batch_size=batch_size, device=device)
        val_scores = scorer.score_batch(val_arr, val_recon).scores
        threshold = calibrate_percentile_threshold(val_scores, percentile=percentile)

    all_scores, all_labels = [], []
    for clip in test_clips:
        recon = predict_reconstructions(model, clip.samples, batch_size=batch_size, device=device)
        res = scorer.score_batch(clip.samples, recon)
        all_scores.append(res.scores)
        all_labels.append(clip.labels)

    return evaluate_anomaly_scores(
        np.concatenate(all_scores),
        np.concatenate(all_labels),
        threshold=threshold,
        fps=fps,
        window_size=win_size,
        min_exceedances=min_hits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baron Federated Learning.")
    parser.add_argument("--dataset", type=str, default="ucsd_ped2")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--flower-sim", action="store_true", help="Use Flower Simulation Engine")
    args = parser.parse_args()

    cfg = get_config()
    result = run_federated_training(
        cfg=cfg,
        dataset_name=args.dataset,
        num_rounds=args.rounds,
        num_clients=args.clients,
        use_flower_sim=args.flower_sim,
    )
    print(f"FL complete ({result['strategy']}): {result['final_metrics']}")


if __name__ == "__main__":
    main()
