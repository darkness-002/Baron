"""Worst-patch spatial scorer, per-node percentile thresholding, and M-of-N trigger."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


@dataclass
class ScoreResult:
    """Detailed anomaly scoring output for a batch of frames."""

    scores: np.ndarray  # (B,) frame-level anomaly score
    error_maps: np.ndarray  # (B, H, W) weighted per-pixel squared error
    worst_patch_boxes: list[tuple[int, int, int, int]]  # (y, x, h, w) per sample


class WorstPatchScorer:
    """Scores reconstruction error maps by worst-patch (or top-k / mean) MSE."""

    def __init__(
        self,
        patch_size: int = 16,
        patch_stride: int = 8,
        aggregation: str = "max",
        topk: int = 5,
        channel_weights: tuple[float, float] | list[float] = (0.5, 0.5),
    ) -> None:
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.aggregation = aggregation
        self.topk = int(topk)
        w = np.asarray(channel_weights, dtype=np.float32)
        self.channel_weights = w / (w.sum() + 1e-8)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "WorstPatchScorer":
        s_cfg = cfg.get("scorer", {})
        return cls(
            patch_size=int(s_cfg.get("patch_size", 16)),
            patch_stride=int(s_cfg.get("patch_stride", 8)),
            aggregation=str(s_cfg.get("aggregation", "max")),
            topk=int(s_cfg.get("topk", 5)),
            channel_weights=s_cfg.get("channel_weights", [0.5, 0.5]),
        )

    def compute_error_map(self, inputs: np.ndarray, recon: np.ndarray) -> np.ndarray:
        """Compute (B, H, W) weighted squared reconstruction error map."""
        sq_err = np.square(inputs.astype(np.float32) - recon.astype(np.float32))
        weights = self.channel_weights.reshape(1, -1, 1, 1)
        return np.sum(sq_err * weights, axis=1)

    def score_batch(self, inputs: np.ndarray, recon: np.ndarray) -> ScoreResult:
        """Score a batch of (B, C, H, W) inputs and reconstructions."""
        error_maps = self.compute_error_map(inputs, recon)
        batch_size, height, width = error_maps.shape
        ps = min(self.patch_size, height, width)
        st = max(1, min(self.patch_stride, ps))

        if self.aggregation == "mean":
            scores = error_maps.mean(axis=(1, 2))
            boxes = [(0, 0, height, width) for _ in range(batch_size)]
            return ScoreResult(scores=scores, error_maps=error_maps, worst_patch_boxes=boxes)

        windows = np.lib.stride_tricks.sliding_window_view(error_maps, (ps, ps), axis=(1, 2))
        strided = windows[:, ::st, ::st, :, :]
        patch_means = strided.mean(axis=(-2, -1))
        nx = patch_means.shape[2]
        flat_patches = patch_means.reshape(batch_size, -1)

        if self.aggregation == "topk_mean":
            k = max(1, min(self.topk, flat_patches.shape[1]))
            topk_vals = np.partition(flat_patches, -k, axis=1)[:, -k:]
            scores = topk_vals.mean(axis=1)
        else:
            scores = flat_patches.max(axis=1)

        best_idx = flat_patches.argmax(axis=1)
        boxes: list[tuple[int, int, int, int]] = []
        for idx in best_idx:
            row_idx = int(idx // nx)
            col_idx = int(idx % nx)
            boxes.append((row_idx * st, col_idx * st, ps, ps))

        return ScoreResult(
            scores=scores.astype(np.float32),
            error_maps=error_maps,
            worst_patch_boxes=boxes,
        )


def calibrate_percentile_threshold(
    normal_scores: np.ndarray | Sequence[float],
    percentile: float = 99.0,
    fallback: float = 0.045,
) -> float:
    """Compute per-node percentile threshold from normal validation scores (Criterion 3)."""
    arr = np.asarray(normal_scores, dtype=np.float32)
    if arr.size == 0:
        return float(fallback)
    return float(np.percentile(arr, float(percentile)))


def min_max_normalize_per_video(clip_scores: Sequence[np.ndarray]) -> np.ndarray:
    """Standard offline per-video min-max normalization for labelled benchmark comparison (E2)."""
    normalized = []
    for scores in clip_scores:
        arr = np.asarray(scores, dtype=np.float32)
        if arr.size == 0:
            continue
        s_min = float(arr.min())
        s_max = float(arr.max())
        denom = s_max - s_min
        if denom <= 1e-12:
            normalized.append(np.zeros_like(arr))
        else:
            normalized.append((arr - s_min) / denom)
    return np.concatenate(normalized) if normalized else np.empty((0,), dtype=np.float32)


@dataclass
class TemporalAlertTrigger:
    """M-of-N sliding-window temporal smoother (default: >=8 of last 10 frames exceed threshold)."""

    threshold: float = 0.045
    window_size: int = 10
    min_exceedances: int = 8
    ema_alpha: float = 0.0
    _exceed_window: deque[int] = field(default_factory=deque, init=False, repr=False)
    _score_window: deque[float] = field(default_factory=deque, init=False, repr=False)
    _ema_score: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        win = max(1, int(self.window_size))
        self._exceed_window = deque(maxlen=win)
        self._score_window = deque(maxlen=win)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], threshold: float | None = None) -> "TemporalAlertTrigger":
        s_cfg = cfg.get("scorer", {})
        return cls(
            threshold=float(threshold if threshold is not None else s_cfg.get("fallback_threshold", 0.045)),
            window_size=int(s_cfg.get("temporal_window_size", 10)),
            min_exceedances=int(s_cfg.get("temporal_min_exceedances", 8)),
            ema_alpha=float(s_cfg.get("smoothing_ema_alpha", 0.0)),
        )

    def reset(self) -> None:
        self._exceed_window.clear()
        self._score_window.clear()
        self._ema_score = None

    def update(self, raw_score: float) -> tuple[float, bool]:
        """Push a frame score and return (display_score, should_alert)."""
        val = float(raw_score)
        if self.ema_alpha > 0.0:
            self._ema_score = (
                val
                if self._ema_score is None
                else self.ema_alpha * val + (1.0 - self.ema_alpha) * self._ema_score
            )
            effective_score = self._ema_score
        else:
            effective_score = val

        self._score_window.append(effective_score)
        self._exceed_window.append(1 if effective_score >= self.threshold else 0)
        hits = sum(self._exceed_window)
        should_alert = hits >= self.min_exceedances
        smoothed_display = float(np.mean(self._score_window))
        return smoothed_display, should_alert


def apply_m_of_n_trigger(
    scores: np.ndarray,
    threshold: float,
    window_size: int = 10,
    min_exceedances: int = 8,
    ema_alpha: float = 0.0,
) -> np.ndarray:
    """Apply M-of-N sliding-window trigger across a 1D score array."""
    trigger = TemporalAlertTrigger(
        threshold=threshold,
        window_size=window_size,
        min_exceedances=min_exceedances,
        ema_alpha=ema_alpha,
    )
    preds = np.zeros(len(scores), dtype=np.int64)
    for idx, s in enumerate(scores):
        _, alert = trigger.update(float(s))
        preds[idx] = 1 if alert else 0
    return preds


def compute_false_alarms_per_hour(
    alert_preds: np.ndarray,
    labels: np.ndarray,
    fps: float = 15.0,
) -> float:
    """Count distinct false-alarm trigger episodes (0->1 transitions on normal frames) per hour."""
    preds = np.asarray(alert_preds, dtype=np.int64)
    y_true = np.asarray(labels, dtype=np.int64)
    normal_mask = y_true == 0
    normal_frames = int(normal_mask.sum())
    if normal_frames == 0 or fps <= 0.0:
        return 0.0

    # Rising edges of alert signal occurring on normal frames
    prev = np.concatenate([[0], preds[:-1]])
    rising_edges = (preds == 1) & (prev == 0) & normal_mask
    false_alarm_events = int(rising_edges.sum())
    normal_hours = normal_frames / (float(fps) * 3600.0)
    return float(false_alarm_events / max(1e-9, normal_hours))


def evaluate_anomaly_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
    fps: float = 15.0,
    window_size: int = 10,
    min_exceedances: int = 8,
) -> dict[str, float]:
    """Compute live-computable ROC-AUC, PR-AUC, EER, F1, and false alarms/hour."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float32)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "eer": float("nan"),
            "f1": float("nan"),
            "false_alarms_per_hour": float("nan"),
            "normal_mean": float(y_score.mean()) if len(y_score) else 0.0,
            "anomaly_mean": float("nan"),
        }

    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    eff_thresh = (
        float(threshold)
        if threshold is not None
        else calibrate_percentile_threshold(y_score[y_true == 0], percentile=95.0)
    )
    preds = apply_m_of_n_trigger(
        y_score,
        threshold=eff_thresh,
        window_size=window_size,
        min_exceedances=min_exceedances,
    )
    f1 = float(f1_score(y_true, preds, zero_division=0))
    fa_per_hr = compute_false_alarms_per_hour(preds, y_true, fps=fps)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "eer": eer,
        "f1": f1,
        "false_alarms_per_hour": fa_per_hr,
        "threshold_used": eff_thresh,
        "normal_mean": float(y_score[y_true == 0].mean()),
        "anomaly_mean": float(y_score[y_true == 1].mean()),
    }
