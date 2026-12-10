"""Dataset loaders for UCSD Ped2, ShanghaiTech, and synthetic fallback clips."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.capture.preprocess import frames_to_two_channel

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}


@dataclass
class ClipData:
    """Preprocessed 2-channel frames and optional frame-level binary labels for a clip."""

    clip_id: str
    scene_id: str
    samples: np.ndarray  # (N, 2, H, W) float32
    labels: np.ndarray  # (N,) int64 (0 = normal, 1 = anomalous)


def _read_image_dir(directory: Path) -> list[np.ndarray]:
    files = sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    frames = []
    for fpath in files:
        with Image.open(fpath) as img:
            frames.append(np.asarray(img))
    return frames


def _read_video_file(video_path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()
    return frames


def _parse_ucsd_ped2_matlab_gt(gt_file: Path, num_clips: int) -> dict[int, list[tuple[int, int]]]:
    """Parse UCSDped2.m TestVideoFile{i}.gt_frame intervals if available."""
    intervals: dict[int, list[tuple[int, int]]] = {}
    if not gt_file.exists():
        return intervals
    text = gt_file.read_text(encoding="utf-8", errors="ignore")
    # Matches patterns like: TestVideoFile{end+1}.gt_frame = [1:180]; or [61:180];
    matches = re.findall(r"gt_frame\s*=\s*\[([^\]]+)\]", text)
    for idx, expr in enumerate(matches[:num_clips], start=1):
        clip_ranges: list[tuple[int, int]] = []
        for part in expr.split(","):
            part = part.strip()
            if ":" in part:
                bounds = [int(x.strip()) for x in part.split(":")]
                if len(bounds) >= 2:
                    clip_ranges.append((bounds[0], bounds[-1]))
        intervals[idx] = clip_ranges
    return intervals


def load_ucsd_ped2_clips(
    root_dir: str | Path,
    split: str = "train",
    width: int = 128,
    height: int = 128,
    stride: int = 1,
    diff_clip_threshold: float = 0.0,
) -> list[ClipData]:
    """Load UCSD Ped2 clips from standard Train/Test directory structure."""
    root = Path(root_dir)
    split_dir = root / ("Train" if split.lower() == "train" else "Test")
    if not split_dir.exists():
        return []

    clip_dirs = sorted(
        [
            d
            for d in split_dir.iterdir()
            if d.is_dir() and not d.name.endswith("_gt")
        ]
    )
    gt_intervals = _parse_ucsd_ped2_matlab_gt(root / "Test" / "UCSDped2.m", len(clip_dirs))

    clips: list[ClipData] = []
    for idx, clip_dir in enumerate(clip_dirs, start=1):
        raw_frames = _read_image_dir(clip_dir)
        if not raw_frames:
            continue
        samples = frames_to_two_channel(
            raw_frames,
            width=width,
            height=height,
            diff_clip_threshold=diff_clip_threshold,
            stride=stride,
            drop_first=True,
        )
        n = len(samples)
        labels = np.zeros(n, dtype=np.int64)

        if split.lower() != "train":
            gt_dir = split_dir / f"{clip_dir.name}_gt"
            if gt_dir.exists():
                gt_frames = _read_image_dir(gt_dir)
                # drop_first=True shifted index by stride
                for i in range(n):
                    orig_idx = i + stride
                    if orig_idx < len(gt_frames) and np.any(gt_frames[orig_idx] > 0):
                        labels[i] = 1
            elif idx in gt_intervals:
                for start_1b, end_1b in gt_intervals[idx]:
                    # Convert 1-based MATLAB frame indices to shifted 0-based indices
                    for frame_1b in range(start_1b, end_1b + 1):
                        shifted = (frame_1b - 1) - stride
                        if 0 <= shifted < n:
                            labels[shifted] = 1

        clips.append(
            ClipData(
                clip_id=clip_dir.name,
                scene_id="ucsd_ped2",
                samples=samples,
                labels=labels,
            )
        )
    return clips


def load_shanghaitech_clips(
    root_dir: str | Path,
    split: str = "train",
    width: int = 128,
    height: int = 128,
    stride: int = 1,
    diff_clip_threshold: float = 0.0,
) -> list[ClipData]:
    """Load ShanghaiTech Campus clips from training/testing folders."""
    root = Path(root_dir)
    is_train = split.lower() == "train"
    sub = root / ("training" if is_train else "testing")
    if not sub.exists():
        return []

    clips: list[ClipData] = []
    frames_root = sub / "frames"
    videos_root = sub / "videos"
    gt_mask_dir = sub / "test_frame_mask"

    if frames_root.exists():
        sources = sorted([d for d in frames_root.iterdir() if d.is_dir()])
        for clip_dir in sources:
            raw_frames = _read_image_dir(clip_dir)
            if not raw_frames:
                continue
            samples = frames_to_two_channel(
                raw_frames,
                width=width,
                height=height,
                diff_clip_threshold=diff_clip_threshold,
                stride=stride,
                drop_first=True,
            )
            labels = np.zeros(len(samples), dtype=np.int64)
            if not is_train:
                mask_file = gt_mask_dir / f"{clip_dir.name}.npy"
                if mask_file.exists():
                    mask = np.load(mask_file).astype(np.int64)
                    shifted_mask = mask[stride : stride + len(samples)]
                    labels[: len(shifted_mask)] = shifted_mask
            scene_id = clip_dir.name.split("_")[0] if "_" in clip_dir.name else "01"
            clips.append(
                ClipData(
                    clip_id=clip_dir.name,
                    scene_id=f"sh_{scene_id}",
                    samples=samples,
                    labels=labels,
                )
            )
    elif videos_root.exists():
        videos = sorted(
            [v for v in videos_root.iterdir() if v.is_file() and v.suffix.lower() in VIDEO_EXTS]
        )
        for vpath in videos:
            raw_frames = _read_video_file(vpath)
            if not raw_frames:
                continue
            samples = frames_to_two_channel(
                raw_frames,
                width=width,
                height=height,
                diff_clip_threshold=diff_clip_threshold,
                stride=stride,
                drop_first=True,
            )
            labels = np.zeros(len(samples), dtype=np.int64)
            scene_id = vpath.stem.split("_")[0] if "_" in vpath.stem else "01"
            clips.append(
                ClipData(
                    clip_id=vpath.stem,
                    scene_id=f"sh_{scene_id}",
                    samples=samples,
                    labels=labels,
                )
            )
    return clips


def generate_synthetic_clips(
    split: str = "train",
    num_clips: int = 4,
    frames_per_clip: int = 60,
    width: int = 128,
    height: int = 128,
    seed: int = 42,
    num_scenes: int = 13,
) -> list[ClipData]:
    """Generate deterministic multi-scene synthetic surveillance clips for testing & E1-E6."""
    rng = np.random.default_rng(seed if split == "train" else seed + 1000)
    yy, xx = np.ogrid[:height, :width]
    clips: list[ClipData] = []

    for c_idx in range(num_clips):
        scene_idx = c_idx % max(1, num_scenes)
        scene_id = f"scene_{scene_idx + 1:02d}"
        bg_level = 0.14 + 0.02 * (scene_idx % 6)
        walkway_y = int(height * (0.40 + 0.04 * (scene_idx % 5)))
        raw_frames: list[np.ndarray] = []
        frame_is_anom: list[int] = []

        anom_start = frames_per_clip // 3
        anom_end = (2 * frames_per_clip) // 3

        for t in range(frames_per_clip + 1):
            img = np.full((height, width), bg_level, dtype=np.float32)
            # Scene-specific static structure
            img[walkway_y - 18 : walkway_y + 18, :] += 0.06
            # Normal smooth pedestrian motion along x
            ped_x = int((12 + t * 2.2 + c_idx * 17) % (width - 16)) + 8
            ped_mask = ((xx - ped_x) ** 2) / 20.0 + ((yy - walkway_y) ** 2) / 64.0 <= 1.0
            img[ped_mask] = 0.72

            is_anom = 0
            if split != "train" and anom_start <= t < anom_end:
                is_anom = 1
                # High-contrast fast erratic anomalous vehicle/object off-walkway
                ax = int((width * 0.25 + (t - anom_start) * 4.5) % (width - 20)) + 10
                ay = int(height * 0.25 + 12 * np.sin(t * 0.5))
                anom_mask = (xx - ax) ** 2 + (yy - ay) ** 2 <= 10**2
                img[anom_mask] = 0.98

            img += rng.normal(0.0, 0.008, size=img.shape).astype(np.float32)
            raw_frames.append(np.clip(img, 0.0, 1.0))
            frame_is_anom.append(is_anom)

        samples = frames_to_two_channel(
            raw_frames, width=width, height=height, stride=1, drop_first=True
        )
        labels = np.asarray(frame_is_anom[1:], dtype=np.int64)
        clips.append(
            ClipData(
                clip_id=f"synth_{split}_{c_idx:02d}",
                scene_id=scene_id,
                samples=samples,
                labels=labels,
            )
        )
    return clips


def load_dataset_clips(
    dataset_name: str,
    cfg: dict,
    split: str = "train",
) -> tuple[list[ClipData], bool]:
    """Load named dataset ('ucsd_ped2' or 'shanghaitech'), with optional synthetic fallback.

    Returns:
        (clips, used_synthetic_fallback)
    """
    cap_cfg = cfg.get("capture", {})
    paths_cfg = cfg.get("paths", {})
    exp_cfg = cfg.get("experiments", {})
    w = int(cap_cfg.get("width", 128))
    h = int(cap_cfg.get("height", 128))
    stride = int(cap_cfg.get("temporal_stride", 1))
    diff_thresh = float(cap_cfg.get("diff_clip_threshold", 0.0))

    name = dataset_name.lower()
    if name == "ucsd_ped2":
        clips = load_ucsd_ped2_clips(
            paths_cfg.get("ucsd_ped2_dir", "data/ucsd_ped2"),
            split=split,
            width=w,
            height=h,
            stride=stride,
            diff_clip_threshold=diff_thresh,
        )
    elif name == "shanghaitech":
        clips = load_shanghaitech_clips(
            paths_cfg.get("shanghaitech_dir", "data/shanghaitech"),
            split=split,
            width=w,
            height=h,
            stride=stride,
            diff_clip_threshold=diff_thresh,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    if clips:
        return clips, False

    if not exp_cfg.get("synthetic_fallback", True):
        raise FileNotFoundError(
            f"Dataset {dataset_name!r} ({split}) not found and synthetic_fallback is disabled."
        )

    total_frames = int(
        exp_cfg.get("synthetic_train_frames", 240)
        if split == "train"
        else exp_cfg.get("synthetic_test_frames", 160)
    )
    num_clips = 4
    frames_per_clip = max(20, total_frames // num_clips)
    synth = generate_synthetic_clips(
        split=split,
        num_clips=num_clips,
        frames_per_clip=frames_per_clip,
        width=w,
        height=h,
        seed=int(cfg.get("project", {}).get("seed", 42)),
    )
    return synth, True


class FramePairDataset(Dataset):
    """PyTorch Dataset wrapping 2-channel frame pairs from a list of ClipData."""

    def __init__(self, clips: Sequence[ClipData]) -> None:
        if not clips:
            self.samples = np.empty((0, 2, 128, 128), dtype=np.float32)
            self.labels = np.empty((0,), dtype=np.int64)
            self.scene_ids: list[str] = []
        else:
            self.samples = np.concatenate([c.samples for c in clips], axis=0)
            self.labels = np.concatenate([c.labels for c in clips], axis=0)
            self.scene_ids = [c.scene_id for c in clips for _ in range(len(c.samples))]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.samples[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y
