"""Simple frame-differencing anomaly detector baseline (for Criterion 1 & E2)."""

from __future__ import annotations

import numpy as np

from src.model.scorer import ScoreResult


class FrameDifferencingBaseline:
    """Computes anomaly scores directly from frame difference channel |I_t - I_{t-1}|.

    Supports either global mean squared/absolute difference or worst-patch pooling
    over the temporal difference map, requiring zero learned parameters.
    """

    def __init__(
        self,
        patch_size: int = 16,
        patch_stride: int = 8,
        aggregation: str = "mean",
        squared: bool = True,
    ) -> None:
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.aggregation = aggregation
        self.squared = squared

    def score_batch(self, inputs: np.ndarray) -> ScoreResult:
        """Score (B, 2, H, W) inputs using Channel 1 (|I_t - I_{t-1}|)."""
        diff = inputs[:, 1, :, :].astype(np.float32)
        error_maps = np.square(diff) if self.squared else np.abs(diff)
        batch_size, height, width = error_maps.shape

        if self.aggregation == "mean":
            scores = error_maps.mean(axis=(1, 2)).astype(np.float32)
            boxes = [(0, 0, height, width) for _ in range(batch_size)]
            return ScoreResult(scores=scores, error_maps=error_maps, worst_patch_boxes=boxes)

        ps = min(self.patch_size, height, width)
        st = max(1, min(self.patch_stride, ps))
        windows = np.lib.stride_tricks.sliding_window_view(error_maps, (ps, ps), axis=(1, 2))
        strided = windows[:, ::st, ::st, :, :]
        patch_means = strided.mean(axis=(-2, -1))
        nx = patch_means.shape[2]
        flat = patch_means.reshape(batch_size, -1)
        scores = flat.max(axis=1).astype(np.float32)
        best_idx = flat.argmax(axis=1)
        boxes = [(int(i // nx) * st, int(i % nx) * st, ps, ps) for i in best_idx]
        return ScoreResult(scores=scores, error_maps=error_maps, worst_patch_boxes=boxes)
