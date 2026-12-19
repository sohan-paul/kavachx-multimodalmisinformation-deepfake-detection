from __future__ import annotations

import math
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
    "noise_anomaly": "Image Diffusion / Noise Artifact",
    "metadata_risk": "EXIF / Metadata Risk",
    "temporal_flicker": "Video Temporal Flicker",
    "sharpness_variance": "Video Sharpness Inconsistency",
    "spectral_flatness": "Audio Spectral Flatness",
    "hf_cutoff_anomaly": "Audio High-Freq Cutoff",
    "text_misinfo_prob": "Text Claim & Stylometry Risk",
    "crossmodal_mismatch_score": "Cross-Modal Context Mismatch",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fusion_meta_model.joblib"

# Verdict bars. app.py's CRITICAL bar should match HIGH_RISK_BAR.
HIGH_RISK_BAR = 0.65
SUSPICIOUS_BAR = 0.45

# Floor applied only when text analysis finds a real photo paired with a false claim.
OOC_FLOOR = 0.70

# Share of the final score taken from the trained model; the rest comes from modality evidence.
MODEL_WEIGHT = 0.5

# Weights for averaging modality probabilities. Averaging, not max(), so one noisy modality cannot decide alone.
MODALITY_WEIGHTS = {"Image": 0.35, "Video": 0.35, "Audio": 0.20, "Text": 0.10}


def _usable(res: dict[str, Any] | None, prob_key: str) -> bool:
    """A result counts only if it has no error and a finite probability. A key with value None means no error."""
    if not res or res.get("error") is not None:
        return False
    value = res.get(prob_key)
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _f(res: dict[str, Any] | None, key: str) -> float:
    """Read a numeric feature. Missing or invalid values become NaN, never a default."""
    if not res:
        return float("nan")
    try:
        value = float(res.get(key))
    except (TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def extract_feature_vector(
    image_res: dict[str, Any] | None = None,
    video_res: dict[str, Any] | None = None,
    audio_res: dict[str, Any] | None = None,
    text_res: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    values: dict[str, float] = {k: float("nan") for k in FEATURE_NAMES}
    active: list[str] = []

    if _usable(image_res, "image_manipulation_prob"):
        active.append("Image")
        for key in ("ela_score", "fft_anomaly", "noise_anomaly", "metadata_risk"):
            values[key] = _f(image_res, key)

    if _usable(video_res, "video_manipulation_prob") and int(video_res.get("frames_analyzed", 0)) > 0:
        active.append("Video")
        values["temporal_flicker"] = _f(video_res, "temporal_flicker")
        values["sharpness_variance"] = _f(video_res, "sharpness_variance")

    if _usable(audio_res, "audio_manipulation_prob") and int(audio_res.get("sample_rate", 0)) > 0:
        active.append("Audio")
        values["spectral_flatness"] = _f(audio_res, "spectral_flatness")
        values["hf_cutoff_anomaly"] = _f(audio_res, "hf_cutoff_anomaly")

    if _usable(text_res, "text_misinfo_prob"):
        active.append("Text")
        values["text_misinfo_prob"] = _f(text_res, "text_misinfo_prob")
        # Cross-modal mismatch only means something when an image is also present.
        if "Image" in active:
            values["crossmodal_mismatch_score"] = _f(text_res, "crossmodal_mismatch_score")

    vector = np.array([[values[name] for name in FEATURE_NAMES]], dtype=np.float32)
    return vector, active, values


def load_fusion_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Any | None:
    path = Path(model_path)
    return joblib.load(path) if path.exists() else None


def _anchor_probability(modality_probs: dict[str, float]) -> float:
    """Weighted average of the modality probabilities that are present."""
    total_weight = sum(MODALITY_WEIGHTS[m] for m in modality_probs)
    weighted_sum = sum(MODALITY_WEIGHTS[m] * p for m, p in modality_probs.items())
    return weighted_sum / total_weight


def predict_fusion(
    image_res: dict[str, Any] | None = None,
    video_res: dict[str, Any] | None = None,
    audio_res: dict[str, Any] | None = None,
    text_res: dict[str, Any] | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    vec, active, raw_values = extract_feature_vector(
        image_res=image_res, video_res=video_res, audio_res=audio_res, text_res=text_res
    )

    if not active:
        return {
            "authenticity_score": 50.0,
            "manipulation_prob": 0.5,
            "verdict": "No Valid Input",
            "confidence": 0.0,
            "active_modalities": [],
            "attributions": {},
            "model_used": "None",
        }

    modality_probs: dict[str, float] = {}
    if "Image" in active:
        modality_probs["Image"] = float(image_res["image_manipulation_prob"])
    if "Video" in active:
        modality_probs["Video"] = float(video_res["video_manipulation_prob"])
    if "Audio" in active:
        modality_probs["Audio"] = float(audio_res["audio_manipulation_prob"])
    if "Text" in active:
        modality_probs["Text"] = float(text_res["text_misinfo_prob"])

    anchor = _anchor_probability(modality_probs)
    uniform_importance = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    model = load_fusion_model(model_path)
    if model is not None:
        # XGBoost handles NaN natively, so partial inputs work without imputation.
        model_prob = float(model.predict_proba(vec)[0, 1])
        raw_prob = MODEL_WEIGHT * model_prob + (1.0 - MODEL_WEIGHT) * anchor
        importances = np.asarray(getattr(model, "feature_importances_", uniform_importance), dtype=float)
        model_used = "XGBoost Late-Fusion Meta-Classifier (blended with modality evidence)"
    else:
        raw_prob = anchor
        importances = uniform_importance
        model_used = "Weighted Modality Average (no trained model found)"

    if importances.shape[0] != len(FEATURE_NAMES):
        importances = uniform_importance

    if "Text" in active and text_res.get("ooc_mismatch_flag"):
        raw_prob = max(raw_prob, OOC_FLOOR)

    raw_prob = float(np.clip(raw_prob, 0.02, 0.98))

    authenticity_score = round((1.0 - raw_prob) * 100.0, 1)
    confidence = round(abs(raw_prob - 0.5) * 2.0, 4)

    if raw_prob >= HIGH_RISK_BAR:
        verdict = "High Risk: Likely Manipulated / Misinformation"
    elif raw_prob >= SUSPICIOUS_BAR:
        verdict = "Suspicious: Manual Verification Recommended"
    else:
        verdict = "Likely Authentic"

    # Signal strength weighted by model importance. This is not a true per-decision explanation.
    attributions = {}
    for idx, feat in enumerate(FEATURE_NAMES):
        value = raw_values[feat]
        if math.isnan(value):
            continue
        attributions[FEATURE_LABELS[feat]] = round(float(value * importances[idx]), 4)
    attributions = dict(sorted(attributions.items(), key=lambda x: x[1], reverse=True))

    return {
        "authenticity_score": authenticity_score,
        "manipulation_prob": round(raw_prob, 4),
        "verdict": verdict,
        "confidence": confidence,
        "active_modalities": active,
        "attributions": attributions,
        "model_used": model_used,
    }