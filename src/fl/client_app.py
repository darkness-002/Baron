"""Flower ClientApp (SuperNode) for Baron TLS-encrypted edge anomaly detection."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from src.config import get_config, resolve_device
from src.fl.certs import format_tls_cli_commands
from src.fl.task import get_parameters, load_partition_dataloaders, set_parameters
from src.model.cae import build_model
from src.model.scorer import WorstPatchScorer, calibrate_percentile_threshold
from src.model.trainer import evaluate_reconstruction_loss, predict_reconstructions, train_one_epoch


class BaronClient(NumPyClient):
    """Flower NumPyClient running local 2-channel CAE training & threshold calibration."""

    def __init__(
        self,
        partition_id: int,
        num_partitions: int,
        cfg: dict[str, Any],
        dataset_name: str = "ucsd_ped2",
    ) -> None:
        self.partition_id = partition_id
        self.num_partitions = num_partitions
        self.cfg = cfg
        self.device = resolve_device(cfg.get("project", {}).get("device", "auto"))
        self.model = build_model(cfg).to(self.device)
        self.train_loader, self.val_loader = load_partition_dataloaders(
            partition_id=partition_id,
            num_partitions=num_partitions,
            cfg=cfg,
            dataset_name=dataset_name,
        )
        self.scorer = WorstPatchScorer.from_config(cfg)
        self.local_threshold = float(cfg.get("scorer", {}).get("fallback_threshold", 0.045))

    def get_parameters(self, config: dict[str, Any]):
        return get_parameters(self.model)

    def calibrate_local_threshold(self) -> float:
        """Calibrate per-node percentile threshold using local normal validation frames."""
        val_samples = []
        for x, _ in self.val_loader:
            val_samples.append(x.numpy())
        if not val_samples:
            return self.local_threshold
        arr = np.concatenate(val_samples, axis=0)
        recon = predict_reconstructions(self.model, arr, batch_size=len(arr), device=self.device)
        scores = self.scorer.score_batch(arr, recon).scores
        pct = float(self.cfg.get("scorer", {}).get("threshold_percentile", 99.0))
        self.local_threshold = calibrate_percentile_threshold(
            scores, percentile=pct, fallback=self.local_threshold
        )
        return self.local_threshold

    def fit(self, parameters, config: dict[str, Any]):
        set_parameters(self.model, parameters)
        fl_cfg = self.cfg.get("federated", {})
        tr_cfg = self.cfg.get("training", {})
        m_cfg = self.cfg.get("model", {})

        local_epochs = int(config.get("local_epochs", fl_cfg.get("local_epochs", 2)))
        lr = float(config.get("learning_rate", tr_cfg.get("learning_rate", 1e-3)))
        wd = float(tr_cfg.get("weight_decay", 1e-5))
        loss_type = str(m_cfg.get("loss", "mse"))
        strategy = str(config.get("strategy", fl_cfg.get("strategy", "fedavg"))).lower()
        proximal_mu = float(config.get("proximal_mu", fl_cfg.get("proximal_mu", 0.01)))

        global_params = (
            [p.detach().clone() for p in self.model.parameters()]
            if strategy == "fedprox" and proximal_mu > 0.0
            else None
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        epoch_losses: list[float] = []
        for _ in range(local_epochs):
            loss = train_one_epoch(
                self.model,
                self.train_loader,
                optimizer,
                device=self.device,
                loss_type=loss_type,
                global_params=global_params,
                proximal_mu=proximal_mu if global_params is not None else 0.0,
            )
            epoch_losses.append(loss)

        val_loss = evaluate_reconstruction_loss(
            self.model, self.val_loader, device=self.device, loss_type=loss_type
        )
        thresh = self.calibrate_local_threshold()

        return (
            get_parameters(self.model),
            len(self.train_loader.dataset),
            {
                "train_loss": float(epoch_losses[-1]),
                "val_loss": float(val_loss),
                "local_threshold": float(thresh),
                "partition_id": int(self.partition_id),
            },
        )

    def evaluate(self, parameters, config: dict[str, Any]):
        set_parameters(self.model, parameters)
        loss_type = str(self.cfg.get("model", {}).get("loss", "mse"))
        val_loss = evaluate_reconstruction_loss(
            self.model, self.val_loader, device=self.device, loss_type=loss_type
        )
        thresh = self.calibrate_local_threshold()
        return (
            float(val_loss),
            len(self.val_loader.dataset),
            {"val_loss": float(val_loss), "local_threshold": float(thresh)},
        )


def client_fn(context: Context):
    """Flower ClientApp factory reading node_config / run_config."""
    cfg = get_config()
    node_cfg = context.node_config or {}
    run_cfg = context.run_config or {}

    partition_id = int(node_cfg.get("partition-id", 0))
    num_partitions = int(
        node_cfg.get("num-partitions", cfg.get("federated", {}).get("num_clients", 3))
    )
    dataset_name = str(run_cfg.get("dataset", "ucsd_ped2"))

    return BaronClient(
        partition_id=partition_id,
        num_partitions=num_partitions,
        cfg=cfg,
        dataset_name=dataset_name,
    ).to_client()


app = ClientApp(client_fn=client_fn)


def main() -> None:
    """Print TLS SuperNode launch command for this edge camera node."""
    parser = argparse.ArgumentParser(description="Baron Flower SuperNode helper.")
    parser.add_argument("--partition-id", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=3)
    args = parser.parse_args()

    cfg = get_config()
    cmds = format_tls_cli_commands(cfg, num_clients=args.num_partitions)
    print(cmds["supernodes"][args.partition_id % len(cmds["supernodes"])])


if __name__ == "__main__":
    main()
