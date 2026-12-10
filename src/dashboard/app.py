"""Streamlit Live UI for Baron Federated Edge Video Anomaly Detection."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure repository root is on sys.path when launched via `streamlit run src/dashboard/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.alerts.mqtt_publisher import AlertPayload
from src.alerts.storage import AlertStore
from src.capture.camera import SyntheticFrameSource
from src.config import get_config, resolve_path
from src.model.cae import build_model
from src.model.onnx_export import ONNXAnomalyDetector, export_to_onnx
from src.model.scorer import TemporalAlertTrigger, WorstPatchScorer


@st.cache_resource
def _get_store(db_path: str, wal_mode: bool) -> AlertStore:
    return AlertStore(db_path=db_path, wal_mode=wal_mode)


@st.cache_resource
def _get_detector(onnx_path_str: str, cfg: dict) -> ONNXAnomalyDetector:
    onnx_path = Path(onnx_path_str)
    if not onnx_path.exists():
        ckpt_path = resolve_path(
            Path(cfg["paths"]["checkpoints_dir"]) / "global_cae.pt"
        )
        model = build_model(cfg)
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        export_to_onnx(model, onnx_path, cfg, verify=False)
    scorer = WorstPatchScorer.from_config(cfg)
    return ONNXAnomalyDetector(onnx_path, scorer=scorer)


def _simulate_batch(
    store: AlertStore,
    detector: ONNXAnomalyDetector,
    camera_id: str,
    threshold: float,
    num_frames: int = 80,
    window_size: int = 10,
    min_exceedances: int = 8,
) -> dict:
    src = SyntheticFrameSource(inject_anomaly_every=40, anomaly_duration=15)
    trigger = TemporalAlertTrigger(
        threshold=threshold,
        window_size=window_size,
        min_exceedances=min_exceedances,
    )
    last_snapshot = None
    best_snapshot = None
    best_score = -1.0

    for cap_frame, gt_anom in src.stream(max_frames=num_frames, throttle=False):
        res, recon, lat_ms = detector.score(cap_frame.tensor_2ch)
        raw_score = float(res.scores[0])
        smoothed, should_alert = trigger.update(raw_score)
        store.insert_score(camera_id, cap_frame.frame_index, raw_score, smoothed, should_alert)
        if should_alert:
            payload = AlertPayload.create(
                camera_id=camera_id,
                score=smoothed,
                threshold=threshold,
                patch_box=res.worst_patch_boxes[0],
                frame_index=cap_frame.frame_index,
                metadata={"inference_ms": round(lat_ms, 3), "source": "dashboard_sim"},
            )
            store.insert_alert(
                event_id=payload.event_id,
                camera_id=payload.camera_id,
                score=payload.score,
                threshold=payload.threshold,
                patch_box=res.worst_patch_boxes[0],
                frame_index=payload.frame_index,
                created_ts=payload.created_ts,
                metadata=payload.metadata,
            )

        snap = {
            "input": cap_frame.tensor_2ch,
            "recon": recon[0],
            "error_map": res.error_maps[0],
            "box": res.worst_patch_boxes[0],
            "score": raw_score,
            "gt_anom": gt_anom,
        }
        last_snapshot = snap
        if raw_score > best_score:
            best_score = raw_score
            best_snapshot = snap

    return best_snapshot or last_snapshot or {}


def main() -> None:
    cfg = get_config()
    dash_cfg = cfg.get("dashboard", {})
    s_cfg = cfg.get("scorer", {})
    sqlite_cfg = cfg.get("alerts", {}).get("sqlite", {})
    paths_cfg = cfg.get("paths", {})
    m_cfg = cfg.get("model", {})

    st.set_page_config(
        page_title=str(dash_cfg.get("title", "Baron — Edge Anomaly Detection")),
        layout="wide",
    )
    st.title(str(dash_cfg.get("title", "Baron — Edge Anomaly Detection")))

    db_path = str(resolve_path(sqlite_cfg.get("db_path", "artifacts/alerts.db"), ensure_parent=True))
    onnx_path = str(
        resolve_path(
            Path(paths_cfg.get("onnx_dir", "artifacts/onnx"))
            / m_cfg.get("onnx_filename", "baron_cae.onnx"),
            ensure_parent=True,
        )
    )

    store = _get_store(db_path, bool(sqlite_cfg.get("wal_mode", True)))
    detector = _get_detector(onnx_path, cfg)

    stats = store.get_summary_stats()
    cameras = ["All"] + stats["cameras"]
    default_cam = str(dash_cfg.get("default_camera_id", "cam-01"))

    with st.sidebar:
        st.header("Controls")
        selected_cam = st.selectbox("Camera Filter", cameras, index=0)
        cam_filter = None if selected_cam == "All" else selected_cam
        threshold = st.slider(
            "Per-Node Anomaly Threshold",
            min_value=0.005,
            max_value=0.250,
            value=float(s_cfg.get("fallback_threshold", 0.045)),
            step=0.005,
            format="%.3f",
        )
        sim_cam = st.text_input("Simulation Camera ID", value=default_cam)
        if st.button("Simulate Edge Stream (80 frames)", use_container_width=True):
            snapshot = _simulate_batch(
                store,
                detector,
                sim_cam,
                threshold,
                num_frames=80,
                window_size=int(s_cfg.get("temporal_window_size", 10)),
                min_exceedances=int(s_cfg.get("temporal_min_exceedances", 8)),
            )
            st.session_state["last_snapshot"] = snapshot
            st.rerun()

        auto_refresh = st.checkbox("Auto-refresh", value=False)
        refresh_sec = int(dash_cfg.get("refresh_interval_seconds", 2))

    # Top KPI row
    filtered_stats = store.get_summary_stats(camera_id=cam_filter)
    scores_rows = store.get_recent_scores(
        limit=int(dash_cfg.get("score_history_points", 300)), camera_id=cam_filter
    )
    latest_score = scores_rows[-1]["smoothed_score"] if scores_rows else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alerts", filtered_stats["total_alerts"])
    c2.metric("Active Alerts", filtered_stats["active_alerts"])
    c3.metric("Latest Smoothed Score", f"{latest_score:.4f}")
    c4.metric("Avg Ingestion Latency", f"{filtered_stats['avg_latency_ms']:.2f} ms")

    # Live Anomaly Score Time-Series
    st.subheader("Live Frame Anomaly Score")
    if scores_rows:
        df_scores = pd.DataFrame(scores_rows)
        chart_df = df_scores[["raw_score", "smoothed_score"]].copy()
        chart_df["threshold"] = threshold
        st.line_chart(chart_df, height=260)
    else:
        st.info("No frame scores recorded yet. Run `src/alerts/edge_runner.py` or click **Simulate Edge Stream**.")

    # Visual Patch Heatmap Snapshot
    snap = st.session_state.get("last_snapshot")
    if snap:
        st.subheader(f"Worst-Patch Spatial Error Inspection (score={snap['score']:.4f})")
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
        axes[0].imshow(snap["input"][0], cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Grayscale Frame $I_t$")
        axes[1].imshow(snap["input"][1], cmap="magma", vmin=0, vmax=0.6)
        axes[1].set_title("Frame Diff $|I_t - I_{t-1}|$")
        axes[2].imshow(snap["recon"][0], cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("CAE Reconstruction")
        axes[3].imshow(snap["error_map"], cmap="hot")
        py, px, ph, pw = snap["box"]
        rect = patches.Rectangle(
            (px, py), pw, ph, linewidth=2, edgecolor="cyan", facecolor="none"
        )
        axes[3].add_patch(rect)
        axes[3].set_title("Error Map + Worst Patch")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Recent Alerts Table
    st.subheader("Recent Anomaly Alerts")
    alerts = store.get_recent_alerts(
        limit=int(dash_cfg.get("max_recent_alerts", 100)), camera_id=cam_filter
    )
    if alerts:
        df_alerts = pd.DataFrame(
            [
                {
                    "ID": a.id,
                    "Camera": a.camera_id,
                    "Frame": a.frame_index,
                    "Score": round(a.score, 5),
                    "Threshold": round(a.threshold, 5),
                    "Patch (y,x,h,w)": f"({a.patch_y},{a.patch_x},{a.patch_h},{a.patch_w})",
                    "Latency (ms)": round(a.latency_ms, 2),
                    "Status": a.status,
                    "Timestamp (UTC)": a.created_at_utc,
                }
                for a in alerts
            ]
        )
        st.dataframe(df_alerts, use_container_width=True, hide_index=True)

        active_ids = [a.id for a in alerts if a.status == "active"]
        if active_ids:
            ack_col1, ack_col2 = st.columns([2, 6])
            ack_id = ack_col1.selectbox("Acknowledge Alert ID", active_ids)
            if ack_col2.button("Acknowledge Selected Alert"):
                store.acknowledge_alert(ack_id)
                st.rerun()
    else:
        st.info("No alerts recorded in SQLite yet.")

    if auto_refresh:
        time.sleep(refresh_sec)
        st.rerun()


if __name__ == "__main__":
    main()
