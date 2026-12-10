"""ONNX export and ONNX Runtime edge inference wrapper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model.cae import ConvAutoencoder2Ch
from src.model.scorer import ScoreResult, WorstPatchScorer


def export_to_onnx(
    model: ConvAutoencoder2Ch,
    output_path: str | Path,
    cfg: dict[str, Any] | None = None,
    verify: bool = True,
) -> Path:
    """Export a trained 2-channel CAE to ONNX format and optionally validate it."""
    m_cfg = (cfg or {}).get("model", {})
    opset = int(m_cfg.get("onnx_opset", 17))
    dynamic_batch = bool(m_cfg.get("onnx_dynamic_batch", True))
    h, w = m_cfg.get("input_size", list(model.input_size))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, model.in_channels, int(h), int(w), dtype=torch.float32)

    dynamic_axes = {"input": {0: "batch"}, "reconstruction": {0: "batch"}} if dynamic_batch else None
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["reconstruction"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    if verify:
        import onnx

        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)

    return out


class ONNXAnomalyDetector:
    """Edge inference wrapper running ONNX Runtime + WorstPatchScorer."""

    def __init__(
        self,
        onnx_path: str | Path,
        scorer: WorstPatchScorer | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.scorer = scorer or WorstPatchScorer()
        avail = ort.get_available_providers()
        selected = providers or (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(self.onnx_path), providers=selected)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def reconstruct(self, batch_2ch: np.ndarray) -> np.ndarray:
        """Run ONNX Runtime forward pass on (B, 2, H, W) float32 array."""
        arr = np.asarray(batch_2ch, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        recon = self.session.run([self.output_name], {self.input_name: arr})[0]
        return np.asarray(recon, dtype=np.float32)

    def score(self, batch_2ch: np.ndarray) -> tuple[ScoreResult, np.ndarray, float]:
        """Reconstruct and score frames; returns (ScoreResult, recon, latency_ms)."""
        arr = np.asarray(batch_2ch, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        t0 = time.perf_counter()
        recon = self.reconstruct(arr)
        result = self.scorer.score_batch(arr, recon)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return result, recon, latency_ms
