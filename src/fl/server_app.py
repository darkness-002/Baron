"""Flower ServerApp (SuperLink) for Baron TLS-encrypted federated aggregation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from flwr.common import Context, Metrics, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from src.config import get_config, resolve_path
from src.fl.certs import format_tls_cli_commands, generate_self_signed_tls_certs
from src.fl.task import get_parameters, set_parameters
from src.model.cae import build_model
from src.model.onnx_export import export_to_onnx


def weighted_average(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Compute sample-weighted average of scalar client metrics."""
    if not metrics:
        return {}
    total_examples = sum(num for num, _ in metrics)
    if total_examples <= 0:
        return {}
    agg: dict[str, float] = {}
    keys = [k for k in metrics[0][1].keys() if isinstance(metrics[0][1][k], (int, float))]
    for key in keys:
        if key == "partition_id":
            continue
        agg[key] = sum(num * float(m.get(key, 0.0)) for num, m in metrics) / total_examples
    return agg


class BaronFedAvg(FedAvg):
    """FedAvg/FedProx server strategy saving global weights & ONNX exports."""

    def __init__(
        self,
        cfg: dict[str, Any],
        checkpoint_path: str | Path | None = None,
        onnx_path: str | Path | None = None,
        round_history: list[dict[str, float]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.round_history = round_history if round_history is not None else []

    def aggregate_fit(self, server_round: int, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            model = build_model(self.cfg)
            set_parameters(model, ndarrays)
            if self.checkpoint_path is not None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), self.checkpoint_path)
            if self.onnx_path is not None:
                export_to_onnx(model, self.onnx_path, self.cfg, verify=False)

            entry = {"round": float(server_round)}
            for k, v in (aggregated_metrics or {}).items():
                if isinstance(v, (int, float)):
                    entry[k] = float(v)
            self.round_history.append(entry)

        return aggregated_parameters, aggregated_metrics


def create_strategy(
    cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
    round_history: list[dict[str, float]] | None = None,
) -> BaronFedAvg:
    """Create the configured Flower aggregation strategy."""
    fl_cfg = cfg.get("federated", {})
    tr_cfg = cfg.get("training", {})

    init_model = build_model(cfg)
    initial_parameters: Parameters = ndarrays_to_parameters(get_parameters(init_model))

    def on_fit_config(server_round: int) -> dict[str, Any]:
        return {
            "server_round": server_round,
            "local_epochs": int(fl_cfg.get("local_epochs", 2)),
            "learning_rate": float(tr_cfg.get("learning_rate", 1e-3)),
            "strategy": str(fl_cfg.get("strategy", "fedavg")),
            "proximal_mu": float(fl_cfg.get("proximal_mu", 0.01)),
        }

    return BaronFedAvg(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        onnx_path=onnx_path,
        round_history=round_history,
        fraction_fit=float(fl_cfg.get("fraction_fit", 1.0)),
        fraction_evaluate=float(fl_cfg.get("fraction_evaluate", 1.0)),
        min_fit_clients=int(fl_cfg.get("min_fit_clients", 3)),
        min_evaluate_clients=int(fl_cfg.get("min_evaluate_clients", 3)),
        min_available_clients=int(fl_cfg.get("min_available_clients", 3)),
        initial_parameters=initial_parameters,
        on_fit_config_fn=on_fit_config,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )


def server_fn(context: Context) -> ServerAppComponents:
    """Flower ServerApp factory for SuperLink deployments & simulations."""
    cfg = get_config()
    run_cfg = context.run_config or {}
    fl_cfg = cfg.get("federated", {})
    paths_cfg = cfg.get("paths", {})

    num_rounds = int(run_cfg.get("num-rounds", fl_cfg.get("num_rounds", 10)))
    ckpt_path = resolve_path(
        Path(paths_cfg.get("checkpoints_dir", "artifacts/checkpoints")) / "global_cae.pt",
        ensure_parent=True,
    )
    onnx_path = resolve_path(
        Path(paths_cfg.get("onnx_dir", "artifacts/onnx"))
        / cfg.get("model", {}).get("onnx_filename", "baron_cae.onnx"),
        ensure_parent=True,
    )

    strategy = create_strategy(cfg, checkpoint_path=ckpt_path, onnx_path=onnx_path)
    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baron Flower TLS SuperLink helper.")
    parser.add_argument("--init-certs", action="store_true", help="Generate self-signed TLS certs")
    args = parser.parse_args()

    cfg = get_config()
    if args.init_certs:
        certs = generate_self_signed_tls_certs(cfg.get("paths", {}).get("certs_dir", "artifacts/certs"))
        print(f"Generated TLS certificates: {certs}")
    cmds = format_tls_cli_commands(cfg, num_clients=int(cfg.get("federated", {}).get("num_clients", 3)))
    print("SuperLink TLS command:\n ", cmds["superlink"])
    print("SuperNode TLS commands:")
    for cmd in cmds["supernodes"]:
        print(" ", cmd)


if __name__ == "__main__":
    main()
