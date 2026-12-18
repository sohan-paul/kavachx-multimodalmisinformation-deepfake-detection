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
    """Compute Error Level Analysis (ELA) heatmap and normalized mean anomaly score."""
    rgb = pil_image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    comp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - comp_arr)

    mean_diff = float(np.mean(diff))
    p95_diff = float(np.percentile(diff, 95))
    ela_score = float(np.clip((0.6 * mean_diff + 0.4 * (p95_diff * 0.35)) / 18.0, 0.0, 1.0))

    amplified = np.clip(diff * scale, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(amplified, cv2.COLOR_RGB2GRAY)
    heatmap_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return heatmap_rgb, ela_score


def compute_fft_spectrum(rgb_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute 2D FFT log-magnitude spectrum and high-frequency energy ratio."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)

    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f_shift))

    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y_grid, x_grid = np.ogrid[:h, :w]
    radius = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)

    high_freq_mask = radius > (min(h, w) * 0.28)
    total_energy = float(np.sum(mag) + 1e-6)
    high_energy = float(np.sum(mag[high_freq_mask]))
    hf_ratio = high_energy / total_energy

    # Generative/upsampled media often diverges from natural high-frequency ratios (~0.35-0.55)
    fft_anomaly = float(np.clip(abs(hf_ratio - 0.45) * 3.2, 0.0, 1.0))

    norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_rgb = cv2.cvtColor(cv2.applyColorMap(norm_mag, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return spectrum_rgb, fft_anomaly


def compute_noise_residual_score(rgb_arr: np.ndarray) -> float:
    """Estimate spatial noise inconsistency via Laplacian residual variance."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray - blur

    h, w = residual.shape
    grid_vars: list[float] = []
    for r in range(0, h - 32, 32):
        for c in range(0, w - 32, 32):
            patch = residual[r : r + 32, c : c + 32]
            grid_vars.append(float(np.var(patch)))

    if len(grid_vars) < 2:
        return 0.5
    arr = np.asarray(grid_vars, dtype=np.float32)
    cv_noise = float(np.std(arr) / (np.mean(arr) + 1e-6))
    return float(np.clip(cv_noise / 2.5, 0.0, 1.0))


def inspect_exif_metadata(pil_image: Image.Image) -> dict[str, Any]:
    """Check EXIF presence and common AI-generator software signatures."""
    raw_exif = pil_image.getexif()
    tags: dict[str, str] = {}
    if raw_exif:
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            tags[tag_name] = str(value)[:120]

    combined_text = " ".join(f"{k}:{v}" for k, v in tags.items()).lower()
    ai_markers = ["midjourney", "dall-e", "dalle", "stable diffusion", "comfyui", "firefly", "imagen", "flux"]
    matched_markers = [m for m in ai_markers if m in combined_text]

    has_exif = len(tags) > 0
    camera_present = any(k in tags for k in ("Make", "Model"))
    metadata_risk = 0.85 if matched_markers else (0.55 if not has_exif else (0.35 if not camera_present else 0.1))

    return {
        "has_exif": has_exif,
        "camera_present": camera_present,
        "ai_markers": matched_markers,
        "metadata_risk": float(metadata_risk),
        "tags_preview": dict(list(tags.items())[:8]),
    }


def analyze_image(pil_image: Image.Image) -> dict[str, Any]:
    """Run full zero-API forensic analysis on a PIL image."""
    rgb = _to_rgb_array(pil_image)
    h, w, _ = rgb.shape

    ela_map, ela_score = compute_ela(pil_image)
    fft_map, fft_anomaly = compute_noise_residual_score(rgb), 0.0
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