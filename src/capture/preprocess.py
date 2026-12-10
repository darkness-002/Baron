"""128x128 grayscale + absolute frame difference preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from PIL import Image


def _to_grayscale_resized(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert an arbitrary HxW or HxWxC uint8/float image to float32 [0, 1] (H, W)."""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] >= 3:
            # Standard ITU-R BT.601 luma weights; works identically for BGR/RGB approx
            # Use OpenCV if available for exact BGR->GRAY, else PIL/numpy fallback.
            try:
                import cv2

                arr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
            except ImportError:
                arr = (
                    0.299 * arr[:, :, 0]
                    + 0.587 * arr[:, :, 1]
                    + 0.114 * arr[:, :, 2]
                )
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if arr.shape[0] != height or arr.shape[1] != width:
        try:
            import cv2

            interp = cv2.INTER_AREA if (arr.shape[0] > height) else cv2.INTER_LINEAR
            arr = cv2.resize(arr.astype(np.float32), (width, height), interpolation=interp)
        except ImportError:
            pil_img = Image.fromarray(arr.astype(np.float32))
            pil_img = pil_img.resize((width, height), Image.Resampling.BILINEAR)
            arr = np.asarray(pil_img, dtype=np.float32)

    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _normalize_brightness(gray: np.ndarray, mode: str = "minmax") -> np.ndarray:
    """Apply optional diurnal brightness normalization to a [0, 1] grayscale image."""
    mode_l = mode.lower()
    if mode_l == "clahe":
        try:
            import cv2

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            eq = clahe.apply((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8))
            return (eq.astype(np.float32) / 255.0)
        except ImportError:
            mode_l = "frame_norm"
    if mode_l == "frame_norm":
        g_min, g_max = float(gray.min()), float(gray.max())
        if g_max - g_min > 1e-6:
            return ((gray - g_min) / (g_max - g_min)).astype(np.float32)
    return gray


@dataclass
class FramePreprocessor:
    """Stateful preprocessor emitting 2-channel tensors: [grayscale, |I_t - I_{t-1}|]."""

    width: int = 128
    height: int = 128
    diff_clip_threshold: float = 0.0
    brightness_norm: str = "minmax"
    _prev_frame: np.ndarray | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear the stored previous frame (call between independent clips)."""
        self._prev_frame = None

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Process a raw frame into a (2, H, W) float32 array in [0, 1]."""
        gray = _to_grayscale_resized(frame, self.width, self.height)
        gray = _normalize_brightness(gray, mode=self.brightness_norm)
        if self._prev_frame is None:
            diff = np.zeros_like(gray, dtype=np.float32)
        else:
            diff = np.abs(gray - self._prev_frame)
            if self.diff_clip_threshold > 0.0:
                diff = np.where(diff >= self.diff_clip_threshold, diff, 0.0).astype(
                    np.float32
                )
        self._prev_frame = gray
        return np.stack([gray, diff], axis=0).astype(np.float32)


def frames_to_two_channel(
    frames: Iterable[np.ndarray],
    width: int = 128,
    height: int = 128,
    diff_clip_threshold: float = 0.0,
    stride: int = 1,
    drop_first: bool = True,
) -> np.ndarray:
    """Convert a sequence of raw frames from one clip into (N, 2, H, W) float32 array.

    Args:
        frames: Ordered frames of a single video clip.
        width: Target width (default 128).
        height: Target height (default 128).
        diff_clip_threshold: Optional noise floor for frame difference.
        stride: Temporal stride between consecutive frames when building pairs.
        drop_first: If True, drops the initial zero-diff frame so every returned
            sample has a real temporal difference.

    Returns:
        Array of shape ``(N, 2, height, width)`` with dtype float32.
    """
    gray_frames = [_to_grayscale_resized(f, width, height) for f in frames]
    if not gray_frames:
        return np.empty((0, 2, height, width), dtype=np.float32)

    if len(gray_frames) <= stride:
        gray = gray_frames[-1]
        diff = np.zeros_like(gray, dtype=np.float32)
        return np.stack([gray, diff], axis=0)[None, ...].astype(np.float32)

    start_idx = stride if drop_first else 0
    samples = []
    for idx in range(start_idx, len(gray_frames)):
        curr = gray_frames[idx]
        prev = gray_frames[max(0, idx - stride)]
        diff = np.abs(curr - prev)
        if diff_clip_threshold > 0.0:
            diff = np.where(diff >= diff_clip_threshold, diff, 0.0).astype(np.float32)
        samples.append(np.stack([curr, diff], axis=0))

    return np.asarray(samples, dtype=np.float32)
