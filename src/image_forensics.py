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
    """Error Level Analysis (ELA) for localized splicing detection."""
    rgb = pil_image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    comp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - comp_arr)

    gray_diff = np.mean(diff, axis=2)
    blocks = cv2.resize(gray_diff, (16, 16), interpolation=cv2.INTER_AREA)
    local_spike = max(0.0, float(np.percentile(blocks, 95) - np.percentile(blocks, 50)))
    ela_score = float(np.clip((local_spike - 2.8) / 12.0 + 0.12, 0.05, 1.0))

    amplified = np.clip(diff * scale, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(amplified, cv2.COLOR_RGB2GRAY)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return heatmap_rgb, ela_score


def compute_fft_spectrum(rgb_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """2D FFT log-magnitude spectrum for GAN/diffusion frequency roll-off & periodic peaks."""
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

    band_ratio = high_mean / (mid_mean + 1e-6)
    # Diffusion images often show steeper HF drop-off (<0.74) or synthetic HF boost (>0.89)
    ratio_dev = max(0.0, abs(band_ratio - 0.81) - 0.06) * 4.5

    p998 = float(np.percentile(mag[high_mask], 99.8))
    peak_z = (p998 - high_mean) / high_std
    peak_dev = max(0.0, (peak_z - 3.4) / 2.5)

    fft_anomaly = float(np.clip(0.55 * ratio_dev + 0.45 * peak_dev + 0.12, 0.05, 1.0))

    norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_rgb = cv2.cvtColor(cv2.applyColorMap(norm_mag, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return spectrum_rgb, fft_anomaly


def compute_diffusion_and_noise_score(rgb_arr: np.ndarray) -> float:
    """Detect both spliced noise jumps AND modern AI diffusion over-smoothness + RGB noise coupling."""
    resized = cv2.resize(rgb_arr, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. High-pass residual (isolates micro-grain vs. smooth diffusion surfaces)
    hp = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    edge_mag = np.sqrt(edges)

    # Measure micro-grain strictly in non-edge regions (skin, walls, backgrounds)
    flat_mask = edge_mag < float(np.percentile(edge_mag, 45))
    flat_grain = float(np.std(hp[flat_mask])) if np.any(flat_mask) else float(np.std(hp))
    strong_edge = float(np.percentile(edge_mag, 90)) + 1e-6

    # AI portraits: crisp edges (high strong_edge) + plastic/denoised flat regions (low flat_grain)
    smooth_ratio = strong_edge / (flat_grain * 45.0 + 1.0)
    diffusion_smooth_score = float(np.clip((smooth_ratio - 1.35) / 2.2, 0.0, 1.0))

    # 2. RGB high-pass cross-correlation (VAE decoders correlate R/G/B noise higher than real CMOS sensors)
    hp_r = resized[:, :, 0].astype(np.float32) - cv2.GaussianBlur(resized[:, :, 0].astype(np.float32), (3, 3), 0)
    hp_g = resized[:, :, 1].astype(np.float32) - cv2.GaussianBlur(resized[:, :, 1].astype(np.float32), (3, 3), 0)
    hp_b = resized[:, :, 2].astype(np.float32) - cv2.GaussianBlur(resized[:, :, 2].astype(np.float32), (3, 3), 0)

    corr_rg = float(np.corrcoef(hp_r.ravel(), hp_g.ravel())[0, 1]) if np.std(hp_r) > 1e-4 and np.std(hp_g) > 1e-4 else 0.0
    corr_gb = float(np.corrcoef(hp_g.ravel(), hp_b.ravel())[0, 1]) if np.std(hp_g) > 1e-4 and np.std(hp_b) > 1e-4 else 0.0
    mean_corr = (abs(corr_rg) + abs(corr_gb)) * 0.5
    rgb_corr_score = float(np.clip((mean_corr - 0.72) / 0.22, 0.0, 1.0))

    # 3. Localized patch noise outlier (catches Photoshop splicing)
    grid_stds = [
        float(np.std(hp[r : r + 32, c : c + 32]))
        for r in range(0, 512 - 32, 32)
        for c in range(0, 512 - 32, 32)
    ]
    log_stds = np.log1p(np.asarray(grid_stds, dtype=np.float32))
    iqr = float(np.percentile(log_stds, 75) - np.percentile(log_stds, 25))
    outlier_jump = (float(np.percentile(log_stds, 95)) - float(np.median(log_stds))) / (iqr + 0.40)
    splice_score = float(np.clip((outlier_jump - 1.7) / 2.4, 0.0, 1.0))

    combined = max(
        0.55 * diffusion_smooth_score + 0.45 * rgb_corr_score,
        splice_score,
    )
    return float(np.clip(combined + 0.10, 0.05, 1.0))


def inspect_exif_metadata(pil_image: Image.Image) -> dict[str, Any]:
    """Check EXIF camera provenance and AI generator signatures."""
    raw_exif = pil_image.getexif()
    tags: dict[str, str] = {}
    if raw_exif:
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            tags[tag_name] = str(value)[:120]

    info_text = " ".join(f"{k}:{v}" for k, v in (pil_image.info or {}).items())
    combined_text = (" ".join(f"{k}:{v}" for k, v in tags.items()) + " " + info_text).lower()

    ai_markers = [
        "midjourney", "dall-e", "dalle", "stable diffusion", "comfyui",
        "firefly", "imagen", "flux", "c2pa", "apob", "leonardo", "ideogram",
    ]
    matched_markers = [m for m in ai_markers if m in combined_text]

    has_exif = len(tags) > 0
    camera_present = any(k in tags for k in ("Make", "Model"))

    if matched_markers:
        metadata_risk = 0.92
    elif camera_present:
        metadata_risk = 0.08
    elif has_exif:
        metadata_risk = 0.22
    else:
        metadata_risk = 0.26

    return {
        "has_exif": has_exif,
        "camera_present": camera_present,
        "ai_markers": matched_markers,
        "metadata_risk": float(metadata_risk),
        "tags_preview": dict(list(tags.items())[:8]),
    }


def analyze_image(pil_image: Image.Image) -> dict[str, Any]:
    """Run unified forensic analysis (splicing + diffusion texture + FFT + EXIF)."""
    rgb = _to_rgb_array(pil_image)
    h, w, _ = rgb.shape

    ela_map, ela_score = compute_ela(pil_image)
    fft_map, fft_anomaly = compute_fft_spectrum(rgb)
    noise_anomaly = compute_diffusion_and_noise_score(rgb)
    exif_info = inspect_exif_metadata(pil_image)

    # Combine weighted average with max-signal boost so either splicing OR diffusion triggers cleanly
    weighted = (
        0.25 * ela_score
        + 0.25 * fft_anomaly
        + 0.35 * noise_anomaly
        + 0.15 * exif_info["metadata_risk"]
    )
    peak_signal = max(ela_score, noise_anomaly, exif_info["metadata_risk"])
    image_manipulation_prob = float(np.clip(0.55 * weighted + 0.45 * peak_signal, 0.05, 0.98))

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