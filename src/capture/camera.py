"""Live webcam / video file capture producing 2-channel preprocessed frames."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from src.capture.preprocess import FramePreprocessor


@dataclass
class CaptureFrame:
    """Single captured frame with timestamp and 2-channel preprocessed tensor."""

    frame_index: int
    timestamp: float
    raw_frame: np.ndarray
    tensor_2ch: np.ndarray  # (2, H, W) float32


@dataclass
class WebcamCapture:
    """Context-managed OpenCV capture stream with 128x128 2-channel preprocessing."""

    source: int | str = 0
    width: int = 128
    height: int = 128
    fps: int = 15
    diff_clip_threshold: float = 0.0
    _cap: object = field(default=None, init=False, repr=False)
    _preprocessor: FramePreprocessor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._preprocessor = FramePreprocessor(
            width=self.width,
            height=self.height,
            diff_clip_threshold=self.diff_clip_threshold,
        )

    def open(self) -> "WebcamCapture":
        import cv2

        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source!r}")
        self._cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self._preprocessor.reset()
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "WebcamCapture":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read(self, frame_index: int = 0) -> CaptureFrame | None:
        if self._cap is None:
            raise RuntimeError("WebcamCapture must be opened before reading.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        tensor_2ch = self._preprocessor.process(frame)
        return CaptureFrame(
            frame_index=frame_index,
            timestamp=time.time(),
            raw_frame=frame,
            tensor_2ch=tensor_2ch,
        )

    def stream(self, max_frames: int | None = None, throttle: bool = False) -> Iterator[CaptureFrame]:
        """Yield CaptureFrame objects until stream ends or max_frames is reached."""
        idx = 0
        period = 1.0 / max(1, self.fps)
        while max_frames is None or idx < max_frames:
            t0 = time.perf_counter()
            item = self.read(frame_index=idx)
            if item is None:
                break
            yield item
            idx += 1
            if throttle:
                elapsed = time.perf_counter() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)


@dataclass
class SyntheticFrameSource:
    """Deterministic synthetic camera stream for offline testing & live demo fallback."""

    width: int = 128
    height: int = 128
    fps: int = 15
    inject_anomaly_every: int = 60
    anomaly_duration: int = 15
    seed: int = 42
    _preprocessor: FramePreprocessor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._preprocessor = FramePreprocessor(width=self.width, height=self.height)

    def _render_frame(self, idx: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
        frame = np.full((self.height, self.width), 0.18, dtype=np.float32)
        # Static background walkway bands
        frame[int(self.height * 0.2) : int(self.height * 0.25), :] = 0.28
        frame[int(self.height * 0.78) : int(self.height * 0.82), :] = 0.28

        # Normal horizontally moving pedestrian blob
        cx = int((idx * 3) % (self.width - 16)) + 8
        cy = int(self.height * 0.52)
        yy, xx = np.ogrid[: self.height, : self.width]
        ped_mask = ((xx - cx) ** 2) / 25.0 + ((yy - cy) ** 2) / 81.0 <= 1.0
        frame[ped_mask] = 0.75

        is_anomaly = (
            self.inject_anomaly_every > 0
            and (idx % self.inject_anomaly_every) >= (self.inject_anomaly_every - self.anomaly_duration)
        )
        if is_anomaly:
            # Fast anomalous bright object moving vertically across walkway
            ax = int(self.width * 0.65)
            ay = int(((idx * 9) % (self.height - 20)) + 10)
            anom_mask = (xx - ax) ** 2 + (yy - ay) ** 2 <= 11**2
            frame[anom_mask] = 0.98

        noise = rng.normal(0.0, 0.01, size=frame.shape).astype(np.float32)
        frame = np.clip(frame + noise, 0.0, 1.0)
        return (frame * 255.0).astype(np.uint8), is_anomaly

    def stream(self, max_frames: int = 200, throttle: bool = False) -> Iterator[tuple[CaptureFrame, bool]]:
        rng = np.random.default_rng(self.seed)
        self._preprocessor.reset()
        period = 1.0 / max(1, self.fps)
        for idx in range(max_frames):
            t0 = time.perf_counter()
            raw, is_anom = self._render_frame(idx, rng)
            tensor_2ch = self._preprocessor.process(raw)
            yield (
                CaptureFrame(
                    frame_index=idx,
                    timestamp=time.time(),
                    raw_frame=raw,
                    tensor_2ch=tensor_2ch,
                ),
                is_anom,
            )
            if throttle:
                elapsed = time.perf_counter() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
