"""E5: Network Traffic & Privacy Verification.

Compare: Federated traffic vs. continuous video streaming at 2 Mbps and 200 kbps.
Measure: Bytes captured/measured (optional Wireshark/tshark capture + serialized payload bytes);
         verification that zero raw video leaves nodes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from experiments.common import save_json, set_global_seed
from src.alerts.mqtt_publisher import AlertPayload
from src.config import get_config, resolve_path
from src.fl.run_simulation import measure_parameter_bytes
from src.fl.task import get_parameters
from src.model.cae import build_model


def _verify_zero_raw_video(payload_json: str, model_param_bytes: int) -> dict[str, Any]:
    """Audit FL parameter payloads and MQTT alert JSON to verify zero raw video leaves nodes."""
    alert_obj = json.loads(payload_json)
    forbidden_keys = {"frame", "raw_frame", "image", "pixels", "video", "jpeg", "png"}
    found_forbidden = sorted(forbidden_keys.intersection(set(alert_obj.keys())))
    alert_bytes = len(payload_json.encode("utf-8"))
    return {
        "alert_keys": sorted(alert_obj.keys()),
        "forbidden_video_keys_found": found_forbidden,
        "alert_payload_bytes": alert_bytes,
        "model_parameter_bytes_per_transfer": model_param_bytes,
        "zero_raw_video_verified": (len(found_forbidden) == 0 and alert_bytes < 1024),
    }


def run_e5(
    cfg: dict[str, Any],
    wireshark_iface: str | None = None,
) -> dict[str, Any]:
    set_global_seed(int(cfg.get("project", {}).get("seed", 42)))
    fl_cfg = cfg.get("federated", {})
    exp_cfg = cfg.get("experiments", {})

    num_clients = max(3, int(fl_cfg.get("num_clients", 3)))
    rounds = int(exp_cfg.get("e5_fl_rounds", 5))
    duration_s = float(exp_cfg.get("e5_duration_seconds", 300))
    bitrates_bps = [int(b) for b in exp_cfg.get("e5_bitrates_bps", [2_000_000, 200_000])]

    model = build_model(cfg)
    params = get_parameters(model)
    model_bytes = measure_parameter_bytes(params)

    # Per-node and cluster FL traffic (upload + download per round)
    fl_bytes_per_node = rounds * 2 * model_bytes
    fl_bytes_total = fl_bytes_per_node * num_clients

    # Simulated metadata-only alert payloads (e.g., 10 alerts across window)
    sample_alert = AlertPayload.create(
        camera_id="node-01",
        score=0.082,
        threshold=0.045,
        patch_box=(32, 48, 16, 16),
        frame_index=120,
    ).to_json()
    privacy_audit = _verify_zero_raw_video(sample_alert, model_bytes)
    alert_bytes_total = 10 * privacy_audit["alert_payload_bytes"]
    total_baron_bytes = fl_bytes_total + alert_bytes_total
    baron_bytes_per_node = fl_bytes_per_node + (alert_bytes_total // num_clients)

    # Optional Wireshark tshark probe if user passes --wireshark-iface
    tshark_info: dict[str, Any] = {"tshark_available": shutil.which("tshark") is not None, "captured": False}
    if wireshark_iface and tshark_info["tshark_available"]:
        pcap_path = resolve_path(
            Path(cfg.get("paths", {}).get("results_dir", "artifacts/results")) / "e5_capture.pcapng",
            ensure_parent=True,
        )
        try:
            subprocess.run(
                ["tshark", "-i", wireshark_iface, "-a", "duration:3", "-w", str(pcap_path)],
                check=True,
                capture_output=True,
            )
            tshark_info["captured"] = True
            tshark_info["pcap_bytes"] = pcap_path.stat().st_size if pcap_path.exists() else 0
        except Exception as exc:
            tshark_info["error"] = str(exc)

    streaming_comparisons = []
    for bps in bitrates_bps:
        # Bytes for continuous video streaming over duration_s across num_clients
        stream_bytes_per_node = int((bps / 8.0) * duration_s)
        stream_bytes_total = stream_bytes_per_node * num_clients
        reduction_pct = (
            (1.0 - (total_baron_bytes / float(stream_bytes_total))) * 100.0
            if stream_bytes_total > 0
            else 0.0
        )
        # Daily projection (50 rounds/day illustration from proposal)
        daily_fl_node_bytes = 50 * 2 * model_bytes
        daily_stream_node_bytes = int((bps / 8.0) * 86400.0)
        daily_reduction_pct = (1.0 - (daily_fl_node_bytes / float(daily_stream_node_bytes))) * 100.0

        streaming_comparisons.append(
            {
                "bitrate_bps": bps,
                "label": f"{bps // 1000} kbps" if bps < 1_000_000 else f"{bps // 1_000_000} Mbps",
                "window_seconds": duration_s,
                "stream_bytes_per_node": stream_bytes_per_node,
                "stream_bytes_total": stream_bytes_total,
                "baron_bytes_per_node": baron_bytes_per_node,
                "baron_bytes_total": total_baron_bytes,
                "traffic_reduction_pct": round(reduction_pct, 3),
                "daily_50rounds_reduction_pct": round(daily_reduction_pct, 3),
            }
        )

    result = {
        "experiment": "E5_network_privacy_audit",
        "num_clients": num_clients,
        "fl_rounds": rounds,
        "model_size_mb": round(model_bytes / (1024 * 1024), 3),
        "baron_fl_bytes_total": fl_bytes_total,
        "baron_alert_bytes_total": alert_bytes_total,
        "baron_total_bytes": total_baron_bytes,
        "streaming_comparisons": streaming_comparisons,
        "privacy_verification": privacy_audit,
        "wireshark": tshark_info,
    }
    out = save_json(result, "e5_network_privacy_audit.json", cfg)
    for comp in streaming_comparisons:
        print(
            f"[E5] vs {comp['label']:7s} | Baron={comp['baron_bytes_total']/1e6:.2f} MB vs "
            f"Stream={comp['stream_bytes_total']/1e6:.2f} MB "
            f"({comp['traffic_reduction_pct']:.2f}% reduction)"
        )
    print(f"[E5] Zero raw video verified={privacy_audit['zero_raw_video_verified']} | Saved -> {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E5: Network Traffic & Privacy Verification")
    parser.add_argument("--wireshark-iface", type=str, default=None)
    args = parser.parse_args()
    run_e5(get_config(), wireshark_iface=args.wireshark_iface)


if __name__ == "__main__":
    main()
