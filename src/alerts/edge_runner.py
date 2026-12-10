"""Live edge inference loop connecting Capture -> ONNX/CAE -> Scorer -> MQTT/SQLite."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.alerts.mqtt_publisher import AlertPayload, MQTTAlertPublisher
from src.alerts.storage import AlertStore
from src.capture.camera import SyntheticFrameSource, WebcamCapture
from src.config import get_config, resolve_path
from src.model.cae import build_model
from src.model.onnx_export import ONNXAnomalyDetector, export_to_onnx
from src.model.scorer import TemporalAlertTrigger, WorstPatchScorer


def run_edge_node(
    camera_id: str = "cam-01",
    source: int | str | None = None,
    use_synthetic: bool = False,
    max_frames: int = 200,
    config_path: str | None = None,
) -> None:
    """Run live anomaly detection loop and emit alerts via MQTT + local SQLite."""
    cfg = get_config(config_path)
    cap_cfg = cfg.get("capture", {})
    s_cfg = cfg.get("scorer", {})
    m_cfg = cfg.get("model", {})
    paths_cfg = cfg.get("paths", {})
    sqlite_cfg = cfg.get("alerts", {}).get("sqlite", {})

    onnx_path = resolve_path(
        Path(paths_cfg.get("onnx_dir", "artifacts/onnx"))
        / m_cfg.get("onnx_filename", "baron_cae.onnx"),
        ensure_parent=True,
    )
    if not onnx_path.exists():
        ckpt_path = resolve_path(
            Path(paths_cfg.get("checkpoints_dir", "artifacts/checkpoints")) / "global_cae.pt"
        )
        model = build_model(cfg)
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        export_to_onnx(model, onnx_path, cfg, verify=False)

    scorer = WorstPatchScorer.from_config(cfg)
    detector = ONNXAnomalyDetector(onnx_path, scorer=scorer)
    trigger = TemporalAlertTrigger.from_config(cfg)

    store = AlertStore(
        db_path=resolve_path(sqlite_cfg.get("db_path", "artifacts/alerts.db"), ensure_parent=True),
        wal_mode=bool(sqlite_cfg.get("wal_mode", True)),
    )

    def _local_sink(payload: AlertPayload) -> None:
        box = payload.patch_box
        store.insert_alert(
            event_id=payload.event_id,
            camera_id=payload.camera_id,
            score=payload.score,
            threshold=payload.threshold,
            patch_box=(box[0], box[1], box[2], box[3]),
            frame_index=payload.frame_index,
            created_ts=payload.created_ts,
            metadata=payload.metadata,
        )

    publisher = MQTTAlertPublisher.from_config(cfg, local_sink=_local_sink)
    publisher.connect()

    try:
        if use_synthetic:
            cam = SyntheticFrameSource(
                width=int(cap_cfg.get("width", 128)),
                height=int(cap_cfg.get("height", 128)),
                fps=int(cap_cfg.get("fps", 15)),
            )
            for cap_frame, _gt_anom in cam.stream(max_frames=max_frames, throttle=False):
                res, _, lat_ms = detector.score(cap_frame.tensor_2ch)
                raw_score = float(res.scores[0])
                smoothed, should_alert = trigger.update(raw_score)
                store.insert_score(
                    camera_id, cap_frame.frame_index, raw_score, smoothed, should_alert
                )
                if should_alert:
                    payload = AlertPayload.create(
                        camera_id=camera_id,
                        score=smoothed,
                        threshold=trigger.threshold,
                        patch_box=res.worst_patch_boxes[0],
                        frame_index=cap_frame.frame_index,
                        metadata={"inference_ms": round(lat_ms, 3)},
                    )
                    publisher.publish(payload)
        else:
            cam_src = source if source is not None else int(cap_cfg.get("camera_index", 0))
            with WebcamCapture(
                source=cam_src,
                width=int(cap_cfg.get("width", 128)),
                height=int(cap_cfg.get("height", 128)),
                fps=int(cap_cfg.get("fps", 15)),
                diff_clip_threshold=float(cap_cfg.get("diff_clip_threshold", 0.0)),
            ) as cam:
                for cap_frame in cam.stream(max_frames=max_frames, throttle=True):
                    res, _, lat_ms = detector.score(cap_frame.tensor_2ch)
                    raw_score = float(res.scores[0])
                    smoothed, should_alert = trigger.update(raw_score)
                    store.insert_score(
                        camera_id, cap_frame.frame_index, raw_score, smoothed, should_alert
                    )
                    if should_alert:
                        payload = AlertPayload.create(
                            camera_id=camera_id,
                            score=smoothed,
                            threshold=trigger.threshold,
                            patch_box=res.worst_patch_boxes[0],
                            frame_index=cap_frame.frame_index,
                            metadata={"inference_ms": round(lat_ms, 3)},
                        )
                        publisher.publish(payload)
    finally:
        publisher.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baron live edge node.")
    parser.add_argument("--camera-id", type=str, default="cam-01")
    parser.add_argument("--source", type=str, default=None, help="Webcam index or video path")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic camera stream")
    parser.add_argument("--max-frames", type=int, default=200)
    args = parser.parse_args()

    src: int | str | None = args.source
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    run_edge_node(
        camera_id=args.camera_id,
        source=src,
        use_synthetic=args.synthetic,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
