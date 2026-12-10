"""Run experiments E1–E6 end-to-end and generate all plots."""

from __future__ import annotations

import argparse

from experiments.e1_training_strategies import run_e1
from experiments.e2_detector_baseline import run_e2
from experiments.e3_cross_scene_heterogeneity import run_e3
from experiments.e4_cold_start_adaptation import run_e4
from experiments.e5_network_privacy_audit import run_e5
from experiments.e6_edge_performance import run_e6
from experiments.plot_results import plot_all
from src.config import get_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baron experiments E1–E6.")
    parser.add_argument("--dataset", type=str, default="ucsd_ped2")
    parser.add_argument("--quick", action="store_true", help="Reduced epochs/rounds for smoke run")
    args = parser.parse_args()

    cfg = get_config()
    e1_epochs = 3 if args.quick else None
    fl_rounds = 2 if args.quick else None

    run_e1(cfg, dataset_name=args.dataset, epochs=e1_epochs, fl_rounds=fl_rounds)
    run_e2(cfg, epochs=e1_epochs)
    run_e3(cfg, rounds=fl_rounds)
    run_e4(cfg, dataset_name=args.dataset, max_epochs=5 if args.quick else None)
    run_e5(cfg)
    run_e6(cfg)
    plot_all(cfg)


if __name__ == "__main__":
    main()
