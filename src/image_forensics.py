from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return image.copy()
    return np.array(image.convert("RGB"))


def compute_ela(pil_image: Image.Image, quality: int = 90, scale: int = 12) -> tuple[np.ndarray, float]:
    """Compute Error Level Analysis (ELA) heatmap and localized splicing anomaly score."""
    rgb = pil_image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    comp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - comp_arr)

    # Measure localized block-level ELA contrast (splices spike locally; web JPEGs compress uniformly)
    gray_diff = np.mean(diff, axis=2)
    blocks = cv2.resize(gray_diff, (16, 16), interpolation=cv2.INTER_AREA)
    p50 = float(np.percentile(blocks, 50))
    p95 = float(np.percentile(blocks, 95))
    local_spike = max(0.0, p95 - p50)

    ela_score = float(np.clip((local_spike - 3.0) / 14.0 + 0.12, 0.05, 1.0))

    amplified = np.clip(diff * scale, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(amplified, cv2.COLOR_RGB2GRAY)
    heatmap_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return heatmap_rgb, ela_score


def compute_fft_spectrum(rgb_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute 2D FFT log-magnitude spectrum using radial band ratios and periodic peak detection."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)

    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f_shift))

    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y_grid, x_grid = np.ogrid[:h, :w]
    radius = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)

    mid_mask = (radius > 16) & (radius <= 52)
    high_mask = (radius > 52) & (radius <= 118)

    mid_mean = float(np.mean(mag[mid_mask]))
    high_mean = float(np.mean(mag[high_mask]))
    high_std = float(np.std(mag[high_mask]) + 1e-6)

    # Natural photos follow a smooth 1/f roll-off (~0.72-0.88 high/mid log-magnitude ratio)
    band_ratio = high_mean / (mid_mean + 1e-6)
    ratio_dev = max(0.0, abs(band_ratio - 0.80) - 0.09) * 3.8

    # Periodic grid/upsampling artifacts produce sharp isolated spikes in the high-frequency ring
    p998 = float(np.percentile(mag[high_mask], 99.8))
    peak_z = (p998 - high_mean) / high_std
    peak_dev = max(0.0, (peak_z - 3.8) / 2.8)

    fft_anomaly = float(np.clip(0.55 * ratio_dev + 0.45 * peak_dev + 0.10, 0.05, 1.0))

    norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_rgb = cv2.cvtColor(cv2.applyColorMap(norm_mag, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return spectrum_rgb, fft_anomaly


def compute_noise_residual_score(rgb_arr: np.ndarray) -> float:
    """Estimate localized noise inconsistency using robust IQR scaling (prevents sky/texture false positives)."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray - blur

    h, w = residual.shape
    grid_stds: list[float] = []
    for r in range(0, h - 32, 32):
        for c in range(0, w - 32, 32):
            patch = residual[r : r + 32, c : c + 32]
            grid_stds.append(float(np.std(patch)))

    if len(grid_stds) < 4:
        return 0.25

    log_stds = np.log1p(np.asarray(grid_stds, dtype=np.float32))
    med = float(np.median(log_stds))
    iqr = float(np.percentile(log_stds, 75) - np.percentile(log_stds, 25))
    p95 = float(np.percentile(log_stds, 95))

    # Outlier jump checks if a spliced region breaks the photo's natural texture spread
    outlier_jump = (p95 - med) / (iqr + 0.40)
    noise_anomaly = float(np.clip((outlier_jump - 1.7) / 2.4 + 0.14, 0.05, 1.0))
    return noise_anomaly


def inspect_exif_metadata(pil_image: Image.Image) -> dict[str, Any]:
    """Check EXIF presence and AI-generator signatures without penalizing web-stripped EXIF."""
    raw_exif = pil_image.getexif()
    tags: dict[str, str] = {}
    if raw_exif:
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            tags[tag_name] = str(value)[:120]

    combined_text = " ".join(f"{k}:{v}" for k, v in tags.items()).lower()
    ai_markers = [
        "midjourney",
        "dall-e",
        "dalle",
        "stable diffusion",
        "comfyui",
        "firefly",
        "imagen",
        "flux",
        "c2pa",
    ]
    matched_markers = [m for m in ai_markers if m in combined_text]

    has_exif = len(tags) > 0
    camera_present = any(k in tags for k in ("Make", "Model"))

    # Missing EXIF is normal for web/Google/WhatsApp downloads, so keep it neutral (0.24)
    if matched_markers:
        metadata_risk = 0.90
    elif camera_present:
        metadata_risk = 0.08
    elif has_exif:
        metadata_risk = 0.20
    else:
        metadata_risk = 0.24

    return {
        "has_exif": has_exif,
        "camera_present": camera_present,
        "ai_markers": matched_markers,
        "metadata_risk": float(metadata_risk),
        "tags_preview": dict(list(tags.items())[:8]),
    }


def analyze_image(pil_image: Image.Image) -> dict[str, Any]:
    """Run calibrated zero-API forensic analysis on a PIL image."""
    rgb = _to_rgb_array(pil_image)
    h, w, _ = rgb.shape

    ela_map, ela_score = compute_ela(pil_image)
    fft_map, fft_anomaly = compute_fft_spectrum(rgb)
    noise_anomaly = compute_noise_residual_score(rgb)
    exif_info = inspect_exif_metadata(pil_image)

    image_manipulation_prob = float(
        np.clip(
            0.35 * ela_score
            + 0.30 * fft_anomaly
            + 0.20 * noise_anomaly
            + 0.15 * exif_info["metadata_risk"],
            0.0,
            1.0,
        )
    )

    return {
        "dimensions": f"{w}x{h}",
        "ela_score": round(ela_score, 4),
        "fft_anomaly": round(fft_anomaly, 4),
        "noise_anomaly": round(noise_anomaly, 4),
        "metadata_risk": round(exif_info["metadata_risk"], 4),
        "image_manipulation_prob": round(image_manipulation_prob, 4),
        "exif": exif_info,
        "ela_heatmap": ela_map,
        "fft_spectrum": fft_map,
    }