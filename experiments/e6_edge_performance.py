"""E6: Edge Inference and Training Performance.

Compare: PyTorch vs. ONNX Runtime.
Measure: Frames per second (FPS), alert latency (seconds), local training time per round (seconds).
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.common import save_json, set_global_seed
from src.alerts.ingestion_service import AlertIngestionService
from src.alerts.mqtt_publisher import AlertPayload, MQTTAlertPublisher
from src.alerts.storage import AlertStore
from src.config import get_config, resolve_path
from src.model.cae import build_model
from src.model.onnx_export import ONNXAnomalyDetector, export_to_onnx
from src.model.scorer import TemporalAlertTrigger, WorstPatchScorer
from src.model.trainer import train_one_epoch


def run_e6(cfg: dict[str, Any]) -> dict[str, Any]:
    set_global_seed(int(cfg.get("project", {}).get("seed", 42)))
    m_cfg = cfg.get("model", {})
    exp_cfg = cfg.get("experiments", {})
    fl_cfg = cfg.get("federated", {})
    paths_cfg = cfg.get("paths", {})

    num_runs = int(exp_cfg.get("e6_benchmark_runs", 60))
    warmup = int(exp_cfg.get("e6_warmup_runs", 10))
    num_events = int(exp_cfg.get("e6_num_events", 40))
    h, w = [int(v) for v in m_cfg.get("input_size", [128, 128])]
    c = int(m_cfg.get("in_channels", 2))

    model = build_model(cfg).to("cpu").eval()
    onnx_path = resolve_path(
        Path(paths_cfg.get("onnx_dir", "artifacts/onnx"))
        / m_cfg.get("onnx_filename", "baron_cae.onnx"),
        ensure_parent=True,
    )
    export_to_onnx(model, onnx_path, cfg, verify=True)

    scorer = WorstPatchScorer.from_config(cfg)
    detector = ONNXAnomalyDetector(onnx_path, scorer=scorer, providers=["CPUExecutionProvider"])

    x_np = np.random.default_rng(42).random((1, c, h, w), dtype=np.float32)
    x_t = torch.from_numpy(x_np)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = scorer.score_batch(x_np, model(x_t).numpy())
            _ = detector.score(x_np)

    # 1. FPS + End-to-end Alert Latency (seconds) for PyTorch vs ONNX Runtime
    def _benchmark_runtime(use_onnx: bool) -> dict[str, float]:
        inf_times_s: list[float] = []
        alert_latencies_s: list[float] = []
        trigger = TemporalAlertTrigger(threshold=0.0, window_size=10, min_exceedances=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlertStore(Path(tmpdir) / "e6.db", wal_mode=True)
            svc = AlertIngestionService(store=store)
            pub = MQTTAlertPublisher.from_config(
                cfg, local_sink=lambda p: svc.ingest_raw(p.to_json())
            )

            total_iters = max(num_runs, num_events)
            for idx in range(total_iters):
                t0 = time.perf_counter()
                if use_onnx:
                    res, _, _ = detector.score(x_np)
                else:
                    with torch.no_grad():
                        recon = model(x_t).numpy()
                        res = scorer.score_batch(x_np, recon)
                t_inf = time.perf_counter() - t0
                if idx < num_runs:
                    inf_times_s.append(t_inf)

                if idx < num_events:
                    _, _ = trigger.update(float(res.scores[0]))
                    payload = AlertPayload.create(
                        camera_id="edge-node-01",
                        score=float(res.scores[0]),
                        threshold=0.045,
                        patch_box=res.worst_patch_boxes[0],
                        frame_index=idx,
                    )
                    pub.publish(payload, bypass_cooldown=True)
                    alert_latencies_s.append(time.perf_counter() - t0)

        mean_inf_s = float(np.mean(inf_times_s))
        return {
            "fps": float(1.0 / max(1e-9, mean_inf_s)),
            "mean_inference_s": mean_inf_s,
            "mean_alert_latency_s": float(np.mean(alert_latencies_s)),
            "p95_alert_latency_s": float(np.percentile(alert_latencies_s, 95)),
        }

    pt_perf = _benchmark_runtime(use_onnx=False)
    ort_perf = _benchmark_runtime(use_onnx=True)

    # 2. Local training time per FL round (seconds) on CPU
    local_epochs = int(fl_cfg.get("local_epochs", 2))
    train_samples = torch.rand((64, c, h, w), dtype=torch.float32)
    train_labels = torch.zeros(64, dtype=torch.long)
    loader = DataLoader(TensorDataset(train_samples, train_labels), batch_size=16, shuffle=True)
    train_model = build_model(cfg).to("cpu")
    opt = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    t_tr0 = time.perf_counter()
    for _ in range(local_epochs):
        train_one_epoch(train_model, loader, opt, device="cpu")
    local_train_time_per_round_s = time.perf_counter() - t_tr0

    result = {
        "experiment": "E6_edge_performance",
        "pytorch_cpu": pt_perf,
        "onnxruntime_cpu": ort_perf,
        "local_training_time_per_round_s": float(local_train_time_per_round_s),
        "local_epochs_per_round": local_epochs,
        "train_frames_per_round": 64,
    }
    out = save_json(result, "e6_edge_performance.json", cfg)
    print(
        f"[E6] PyTorch FPS={pt_perf['fps']:.1f} (alert={pt_perf['mean_alert_latency_s']*1000:.2f}ms) | "
        f"ONNX FPS={ort_perf['fps']:.1f} (alert={ort_perf['mean_alert_latency_s']*1000:.2f}ms) | "
        f"Train/round={local_train_time_per_round_s:.2f}s | Saved -> {out}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E6: Edge Inference & Training Performance")
    parser.parse_args()
    run_e6(get_config())


if __name__ == "__main__":
    main()
