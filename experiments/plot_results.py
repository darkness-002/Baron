"""Plot all available E1–E6 experiment outputs into artifacts/plots/."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import load_json
from src.config import get_config, resolve_path


def plot_all(cfg: dict[str, Any]) -> list[Path]:
    plots_dir = resolve_path(cfg.get("paths", {}).get("plots_dir", "artifacts/plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    plt.style.use("seaborn-v0_8-whitegrid")

    # E1: Training strategies (AUC, F1, FA/hr)
    e1 = load_json("e1_training_strategies.json", cfg)
    if e1:
        strats = e1.get("strategies", {})
        names = list(strats.keys())
        aucs = [strats[k].get("roc_auc", 0) for k in names]
        f1s = [strats[k].get("f1", 0) for k in names]
        fas = [strats[k].get("false_alarms_per_hour", 0) for k in names]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        x = np.arange(len(names))
        axes[0].bar(x - 0.18, aucs, width=0.36, label="ROC AUC")
        axes[0].bar(x + 0.18, f1s, width=0.36, label="F1 (8-of-10)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names, rotation=15)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("E1 Training Strategies: ROC AUC & F1")
        axes[0].legend()

        axes[1].bar(names, fas, color="#d62728")
        axes[1].set_title("E1 False Alarms per Hour")
        axes[1].set_ylabel("False Alarms / Hour")
        axes[1].tick_params(axis="x", rotation=15)
        plt.tight_layout()
        p = plots_dir / "e1_training_strategies.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    # E2: CAE vs Frame Differencing on UCSD Ped2 & ShanghaiTech
    e2 = load_json("e2_detector_baseline.json", cfg)
    if e2:
        ds = e2.get("datasets", {})
        ds_names = list(ds.keys())
        fig, ax = plt.subplots(figsize=(8, 4.2))
        x = np.arange(len(ds_names))
        w = 0.2
        ax.bar(x - 1.5 * w, [ds[d]["cae_worst_patch"]["live_roc_auc"] for d in ds_names], w, label="CAE (Live)")
        ax.bar(x - 0.5 * w, [ds[d]["cae_worst_patch"]["per_video_norm_roc_auc"] for d in ds_names], w, label="CAE (Per-Video Norm)")
        ax.bar(x + 0.5 * w, [ds[d]["frame_differencing"]["live_roc_auc"] for d in ds_names], w, label="FrameDiff (Live)")
        ax.bar(x + 1.5 * w, [ds[d]["frame_differencing"]["per_video_norm_roc_auc"] for d in ds_names], w, label="FrameDiff (Per-Video Norm)")
        ax.set_xticks(x)
        ax.set_xticklabels(ds_names)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("ROC AUC")
        ax.set_title("E2 CAE vs. Frame Differencing Baseline")
        ax.legend()
        plt.tight_layout()
        p = plots_dir / "e2_detector_baseline.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    # E3: Cross-scene ROC AUC (FedAvg vs FedProx)
    e3 = load_json("e3_cross_scene_heterogeneity.json", cfg)
    if e3:
        st_data = e3.get("strategies", {})
        scenes = sorted(st_data.get("fedavg", {}).get("per_scene_roc_auc", {}).keys())
        if scenes:
            fig, ax = plt.subplots(figsize=(11, 4.2))
            x = np.arange(len(scenes))
            ax.bar(x - 0.18, [st_data["fedavg"]["per_scene_roc_auc"].get(s, 0) for s in scenes], 0.36, label="FedAvg")
            ax.bar(x + 0.18, [st_data["fedprox"]["per_scene_roc_auc"].get(s, 0) for s in scenes], 0.36, label="FedProx")
            ax.set_xticks(x)
            ax.set_xticklabels(scenes, rotation=35, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("ROC AUC")
            ax.set_title("E3 Cross-Scene Heterogeneity: Per-Scene ROC AUC")
            ax.legend()
            plt.tight_layout()
            p = plots_dir / "e3_cross_scene_heterogeneity.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            generated.append(p)

    # E4: Cold-start adaptation curves
    e4 = load_json("e4_cold_start_adaptation.json", cfg)
    if e4:
        curves = e4.get("auc_curves", {})
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ep_x = np.arange(1, len(curves.get("from_scratch", [])) + 1)
        ax.plot(ep_x, curves.get("from_scratch", []), marker="o", label="From Scratch")
        ax.plot(ep_x, curves.get("global_init", []), marker="s", label="Global-Model Init")
        ax.axhline(e4.get("target_95pct_auc", 0), linestyle="--", color="gray", label="95% Scratch Final AUC")
        ax.set_xlabel("Local Epochs")
        ax.set_ylabel("Live ROC AUC")
        ax.set_title("E4 Cold-Start Adaptation Curve")
        ax.legend()
        plt.tight_layout()
        p = plots_dir / "e4_cold_start_adaptation.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    # E5: Network Traffic Comparison
    e5 = load_json("e5_network_privacy_audit.json", cfg)
    if e5:
        comps = e5.get("streaming_comparisons", [])
        if comps:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            labels = ["Baron FL + Alerts"] + [f"Video ({c['label']})" for c in comps]
            mbs = [e5["baron_total_bytes"] / 1e6] + [c["stream_bytes_total"] / 1e6 for c in comps]
            ax.bar(labels, mbs, color=["#2ca02c", "#1f77b4", "#ff7f0e"])
            ax.set_yscale("log")
            ax.set_ylabel("Total Transferred Data (MB, log scale)")
            ax.set_title("E5 Network Traffic: Federated vs. Continuous Video")
            plt.tight_layout()
            p = plots_dir / "e5_network_privacy_audit.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            generated.append(p)

    # E6: PyTorch vs ONNX Runtime FPS & Alert Latency
    e6 = load_json("e6_edge_performance.json", cfg)
    if e6:
        pt = e6.get("pytorch_cpu", {})
        ort = e6.get("onnxruntime_cpu", {})
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
        axes[0].bar(["PyTorch CPU", "ONNX Runtime CPU"], [pt.get("fps", 0), ort.get("fps", 0)], color=["#1f77b4", "#2ca02c"])
        axes[0].set_ylabel("Frames Per Second (FPS)")
        axes[0].set_title("E6 Edge Inference Throughput (FPS)")
        axes[1].bar(
            ["PyTorch CPU", "ONNX Runtime CPU"],
            [pt.get("mean_alert_latency_s", 0) * 1000.0, ort.get("mean_alert_latency_s", 0) * 1000.0],
            color=["#1f77b4", "#2ca02c"],
        )
        axes[1].set_ylabel("Alert Latency (ms)")
        axes[1].set_title("E6 End-to-End Alert Latency")
        plt.tight_layout()
        p = plots_dir / "e6_edge_performance.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    print(f"[Plot] Generated {len(generated)} figure(s) in {plots_dir}")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Baron E1–E6 results.")
    parser.parse_args()
    plot_all(get_config())


if __name__ == "__main__":
    main()
