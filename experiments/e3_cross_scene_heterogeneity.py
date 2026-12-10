"""E3: Different Scenes Across Clients (ShanghaiTech 13 scenes & local).

Compare: FedAvg vs. FedProx.
Measure: ROC AUC per scene and mean AUC.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from experiments.common import evaluate_model_live_and_norm, save_json, set_global_seed
from src.capture.datasets import generate_synthetic_clips, load_dataset_clips
from src.config import get_config, resolve_device
from src.fl.run_simulation import run_federated_training
from src.model.scorer import WorstPatchScorer


def run_e3(
    cfg: dict[str, Any],
    rounds: int | None = None,
    clients: int | None = None,
) -> dict[str, Any]:
    seed = int(cfg.get("project", {}).get("seed", 42))
    exp_cfg = cfg.get("experiments", {})
    fl_cfg = cfg.get("federated", {})
    device = resolve_device(cfg.get("project", {}).get("device", "auto"))

    num_rounds = int(rounds if rounds is not None else exp_cfg.get("e3_rounds", 6))
    num_clients = max(3, int(clients if clients is not None else fl_cfg.get("num_clients", 3)))
    num_scenes = int(exp_cfg.get("e3_shanghaitech_scenes", 13))

    test_clips, used_synth = load_dataset_clips("shanghaitech", cfg, split="test")
    if used_synth:
        # Ensure all 13 scenes are represented in synthetic fallback mode
        test_clips = generate_synthetic_clips(
            split="test", num_clips=num_scenes, frames_per_clip=45, seed=seed, num_scenes=num_scenes
        )

    clips_by_scene: dict[str, list] = defaultdict(list)
    for clip in test_clips:
        clips_by_scene[clip.scene_id].append(clip)

    scorer = WorstPatchScorer.from_config(cfg)
    strategies_out: dict[str, Any] = {}

    for strategy in ("fedavg", "fedprox"):
        set_global_seed(seed)
        sub_cfg = get_config(
            overrides={
                "federated": {
                    "strategy": strategy,
                    "partitioning": "by_scene",
                    "num_rounds": num_rounds,
                    "num_clients": num_clients,
                }
            }
        )
        fl_res = run_federated_training(
            sub_cfg,
            dataset_name="shanghaitech",
            num_rounds=num_rounds,
            num_clients=num_clients,
        )
        global_model = fl_res["global_model"]

        per_scene_auc: dict[str, float] = {}
        for scene_id in sorted(clips_by_scene.keys()):
            m, _, _ = evaluate_model_live_and_norm(
                global_model, clips_by_scene[scene_id], scorer, sub_cfg, device=device
            )
            per_scene_auc[scene_id] = float(m["roc_auc"])

        valid_aucs = [v for v in per_scene_auc.values() if not np.isnan(v)]
        mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
        strategies_out[strategy] = {
            "per_scene_roc_auc": per_scene_auc,
            "mean_roc_auc": mean_auc,
            "history": fl_res["history"],
        }

    result = {
        "experiment": "E3_cross_scene_heterogeneity",
        "dataset": "shanghaitech",
        "used_synthetic_fallback": used_synth,
        "num_scenes": len(clips_by_scene),
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "strategies": strategies_out,
    }
    out = save_json(result, "e3_cross_scene_heterogeneity.json", cfg)
    print(
        f"[E3] Saved -> {out} ({len(clips_by_scene)} scenes) | "
        f"FedAvg mean AUC={strategies_out['fedavg']['mean_roc_auc']:.4f}, "
        f"FedProx mean AUC={strategies_out['fedprox']['mean_roc_auc']:.4f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: Cross-Scene Heterogeneity (FedAvg vs FedProx)")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--clients", type=int, default=None)
    args = parser.parse_args()
    run_e3(get_config(), rounds=args.rounds, clients=args.clients)


if __name__ == "__main__":
    main()
