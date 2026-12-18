from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np

FEATURE_NAMES = [
    "ela_score",
    "fft_anomaly",
    "noise_anomaly",
    "metadata_risk",
    "temporal_flicker",
    "sharpness_variance",
    "spectral_flatness",
    "hf_cutoff_anomaly",
    "text_misinfo_prob",
    "crossmodal_mismatch_score",
]

FEATURE_LABELS = {
    "ela_score": "Image ELA Compression Anomaly",
    "fft_anomaly": "Image FFT Frequency Artifact",
    "noise_anomaly": "Image Noise Residual Variance",
    "metadata_risk": "EXIF / Metadata Risk",
    "temporal_flicker": "Video Temporal Flicker",
    "sharpness_variance": "Video Sharpness Inconsistency",
    "spectral_flatness": "Audio Spectral Flatness",
    "hf_cutoff_anomaly": "Audio High-Freq Cutoff",
    "text_misinfo_prob": "Text Claim & Stylometry Risk",
    "crossmodal_mismatch_score": "Cross-Modal Context Mismatch",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fusion_meta_model.joblib"


def extract_feature_vector(
    image_res: dict[str, Any] | None = None,
    video_res: dict[str, Any] | None = None,
    audio_res: dict[str, Any] | None = None,
    text_res: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Build a 10-feature vector using NaN for absent modalities (natively supported by XGBoost)."""
    values: dict[str, float] = {k: float("nan") for k in FEATURE_NAMES}
    active_modalities: list[str] = []

    if image_res and "error" not in image_res:
        active_modalities.append("Image")
        values["ela_score"] = float(image_res.get("ela_score", 0.5))
        values["fft_anomaly"] = float(image_res.get("fft_anomaly", 0.5))
        values["noise_anomaly"] = float(image_res.get("noise_anomaly", 0.5))
        values["metadata_risk"] = float(image_res.get("metadata_risk", 0.5))

    if video_res and "error" not in video_res and video_res.get("frames_analyzed", 0) > 0:
        active_modalities.append("Video")
        values["temporal_flicker"] = float(video_res.get("temporal_flicker", 0.5))
        values["sharpness_variance"] = float(video_res.get("sharpness_variance", 0.5))

    if audio_res and "error" not in audio_res and audio_res.get("sample_rate", 0) > 0:
        active_modalities.append("Audio")
        values["spectral_flatness"] = float(audio_res.get("spectral_flatness", 0.5))
        values["hf_cutoff_anomaly"] = float(audio_res.get("hf_cutoff_anomaly", 0.5))

    if text_res:
        active_modalities.append("Text")
        values["text_misinfo_prob"] = float(text_res.get("text_misinfo_prob", 0.5))
        if image_res is not None:
            values["crossmodal_mismatch_score"] = float(text_res.get("crossmodal_mismatch_score", 0.0))

    vector = np.array([[values[name] for name in FEATURE_NAMES]], dtype=np.float32)
    return vector, active_modalities, values


def load_fusion_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Any | None:
    path = Path(model_path)
    if path.exists():
        return joblib.load(path)
    return None


def predict_fusion(
    image_res: dict[str, Any] | None = None,
    video_res: dict[str, Any] | None = None,
    audio_res: dict[str, Any] | None = None,
    text_res: dict[str, Any] | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Combine available modality signals into a calibrated Authenticity Score and feature attribution."""
    vec, active_modalities, raw_values = extract_feature_vector(
        image_res=image_res,
        video_res=video_res,
        audio_res=audio_res,
        text_res=text_res,
    )

    if not active_modalities:
        return {
            "authenticity_score": 50.0,
            "manipulation_prob": 0.5,
            "verdict": "No Input Provided",
            "confidence": 0.0,
            "active_modalities": [],
            "attributions": {},
            "model_used": "None",
        }

    model = load_fusion_model(model_path)
    if model is not None:
        raw_prob = float(model.predict_proba(vec)[0, 1])
        model_used = "XGBoost Late-Fusion Meta-Classifier"
        importances = getattr(model, "feature_importances_", np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES))
    else:
        valid_vals = [v for v in raw_values.values() if not np.isnan(v)]
        raw_prob = float(np.mean(valid_vals)) if valid_vals else 0.5
        model_used = "Weighted Heuristic Fallback"
        importances = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    # Boost manipulation probability when an explicit Out-of-Context (OOC) mismatch is flagged
    if text_res and text_res.get("ooc_mismatch_flag"):
        raw_prob = float(np.clip(max(raw_prob, 0.72), 0.0, 1.0))

    authenticity_score = round((1.0 - raw_prob) * 100.0, 1)
    confidence = round(abs(raw_prob - 0.5) * 2.0, 4)

    if raw_prob >= 0.65:
        verdict = "High Risk: Likely Manipulated / Misinformation"
    elif raw_prob >= 0.42:
        verdict = "Suspicious: Manual Verification Recommended"
    else:
        verdict = "Likely Authentic"

    # Compute normalized per-feature attribution only for active (non-NaN) features
    attributions: dict[str, float] = {}
    for idx, feat in enumerate(FEATURE_NAMES):
        val = raw_values[feat]
        if not np.isnan(val):
            attributions[FEATURE_LABELS[feat]] = round(float(val * (0.5 + importances[idx])), 4)

    attributions = dict(sorted(attributions.items(), key=lambda x: x[1], reverse=True))

    return {
        "authenticity_score": authenticity_score,
        "manipulation_prob": round(raw_prob, 4),
        "verdict": verdict,
        "confidence": confidence,
        "active_modalities": active_modalities,
        "attributions": attributions,
        "model_used": model_used,
    }