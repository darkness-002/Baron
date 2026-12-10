"""2-channel Convolutional Autoencoder, baseline, worst-patch scorer, and ONNX export."""

from src.model.baseline import FrameDifferencingBaseline
from src.model.cae import ConvAutoencoder2Ch, build_model, compute_reconstruction_loss
from src.model.onnx_export import ONNXAnomalyDetector, export_to_onnx
from src.model.scorer import (
    ScoreResult,
    TemporalAlertTrigger,
    WorstPatchScorer,
    apply_m_of_n_trigger,
    calibrate_percentile_threshold,
    compute_false_alarms_per_hour,
    evaluate_anomaly_scores,
    min_max_normalize_per_video,
)
from src.model.trainer import (
    evaluate_reconstruction_loss,
    fit_model,
    predict_reconstructions,
    train_one_epoch,
)

__all__ = [
    "ConvAutoencoder2Ch",
    "FrameDifferencingBaseline",
    "ONNXAnomalyDetector",
    "ScoreResult",
    "TemporalAlertTrigger",
    "WorstPatchScorer",
    "apply_m_of_n_trigger",
    "build_model",
    "calibrate_percentile_threshold",
    "compute_false_alarms_per_hour",
    "compute_reconstruction_loss",
    "evaluate_anomaly_scores",
    "evaluate_reconstruction_loss",
    "export_to_onnx",
    "fit_model",
    "min_max_normalize_per_video",
    "predict_reconstructions",
    "train_one_epoch",
]
