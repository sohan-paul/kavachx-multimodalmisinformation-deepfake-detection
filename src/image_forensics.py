from __future__ import annotations

import io
import re
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image

# A pixel-level signal counts as "strong" only above this level.
AGREE_THRESHOLD = 0.6

# Whole-word patterns for AI generator signatures in metadata.
# c2pa is intentionally excluded: it indicates provenance, not AI generation.
AI_MARKER_PATTERNS = [
    r"midjourney",
    r"dall-?e",
    r"stable[ -]?diffusion",
    r"comfyui",
    r"\bfirefly\b",
    r"\bimagen\b",
    r"\bflux\b",
    r"\bleonardo\b",
    r"\bideogram\b",
]


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return image.copy()
    return np.array(image.convert("RGB"))


def compute_ela(pil_image: Image.Image, quality: int = 90, scale: int = 12) -> tuple[np.ndarray, float]:
    """Error Level Analysis. Scores only strong local spikes, with no baseline offset."""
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
    ela_score = float(np.clip((local_spike - 3.5) / 12.0, 0.0, 1.0))

    amplified = np.clip(diff * scale, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(amplified, cv2.COLOR_RGB2GRAY)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return heatmap_rgb, ela_score


def compute_fft_spectrum(rgb_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """2D FFT spectrum. Anomaly comes only from measured deviations, with no baseline offset."""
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
    ratio_dev = max(0.0, abs(band_ratio - 0.81) - 0.10) * 3.0

    p998 = float(np.percentile(mag[high_mask], 99.8))
    peak_z = (p998 - high_mean) / high_std
    peak_dev = max(0.0, (peak_z - 4.0) / 2.5)

    fft_anomaly = float(np.clip(0.5 * ratio_dev + 0.5 * peak_dev, 0.0, 1.0))

    norm_mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_rgb = cv2.cvtColor(cv2.applyColorMap(norm_mag, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return spectrum_rgb, fft_anomaly


def compute_diffusion_and_noise_score(rgb_arr: np.ndarray) -> float:
    """Spliced-region noise outliers and unusually smooth flat areas. No baseline offset."""
    resized = cv2.resize(rgb_arr, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)

    hp = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy)

    flat_mask = edge_mag < float(np.percentile(edge_mag, 45))
    flat_grain = float(np.std(hp[flat_mask])) if np.any(flat_mask) else float(np.std(hp))
    strong_edge = float(np.percentile(edge_mag, 90)) + 1e-6

    # Phone night mode and HDR also smooth flat areas, so this is a weak signal on its own.
    smooth_ratio = strong_edge / (flat_grain * 45.0 + 1.0)
    diffusion_smooth_score = float(np.clip((smooth_ratio - 1.8) / 2.4, 0.0, 1.0))

    # Localized noise outliers, which is the main signal for Photoshop-style splicing.
    grid_stds = [
        float(np.std(hp[r : r + 32, c : c + 32]))
        for r in range(0, 512 - 32, 32)
        for c in range(0, 512 - 32, 32)
    ]
    log_stds = np.log1p(np.asarray(grid_stds, dtype=np.float32))
    iqr = float(np.percentile(log_stds, 75) - np.percentile(log_stds, 25))
    outlier_jump = (float(np.percentile(log_stds, 95)) - float(np.median(log_stds))) / (iqr + 0.40)
    splice_score = float(np.clip((outlier_jump - 2.0) / 2.4, 0.0, 1.0))

    return float(max(0.6 * splice_score, 0.5 * diffusion_smooth_score))


def compute_rgb_correlation(rgb_arr: np.ndarray) -> float:
    """Diagnostic only. Camera demosaicing and JPEG also correlate channels, so this is not scored."""
    resized = cv2.resize(rgb_arr, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = [resized[:, :, i] - cv2.GaussianBlur(resized[:, :, i], (3, 3), 0) for i in range(3)]
    corrs = []
    for a, b in ((0, 1), (1, 2)):
        if np.std(hp[a]) > 1e-4 and np.std(hp[b]) > 1e-4:
            corrs.append(abs(float(np.corrcoef(hp[a].ravel(), hp[b].ravel())[0, 1])))
    return float(np.mean(corrs)) if corrs else 0.0


def inspect_exif_metadata(pil_image: Image.Image) -> dict[str, Any]:
    """Check camera provenance and AI generator signatures. Missing metadata is neutral-to-low risk."""
    raw_exif = pil_image.getexif()
    tags: dict[str, str] = {}
    if raw_exif:
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            tags[tag_name] = str(value)[:120]

    info_text = " ".join(f"{k}:{v}" for k, v in (pil_image.info or {}).items())
    combined_text = (" ".join(f"{k}:{v}" for k, v in tags.items()) + " " + info_text).lower()

    matched_markers = [
        pattern.strip(r"\b") for pattern in AI_MARKER_PATTERNS
        if re.search(pattern, combined_text)
    ]

    has_exif = len(tags) > 0
    camera_present = any(k in tags for k in ("Make", "Model"))

    if matched_markers:
        metadata_risk = 0.95
    elif camera_present:
        metadata_risk = 0.05
    else:
        # Stripped metadata is normal for WhatsApp and gallery copies, so it is not suspicious.
        metadata_risk = 0.20

    return {
        "datetime": tags.get("DateTimeOriginal") or tags.get("DateTime") or "",
        "has_exif": has_exif,
        "camera_present": camera_present,
        "ai_markers": matched_markers,
        "metadata_risk": float(metadata_risk),
        "tags_preview": dict(list(tags.items())[:8]),
    }


def analyze_image(pil_image: Image.Image) -> dict[str, Any]:
    """Unified image forensics. Pixel evidence leads; metadata adjusts, never dominates alone."""
    rgb = _to_rgb_array(pil_image)
    h, w, _ = rgb.shape

    ela_map, ela_score = compute_ela(pil_image)
    fft_map, fft_anomaly = compute_fft_spectrum(rgb)
    noise_anomaly = compute_diffusion_and_noise_score(rgb)
    exif_info = inspect_exif_metadata(pil_image)
    rgb_corr = compute_rgb_correlation(rgb)

    pixel_scores = {"ela": ela_score, "fft": fft_anomaly, "noise": noise_anomaly}

    evidence = 0.35 * ela_score + 0.25 * fft_anomaly + 0.40 * noise_anomaly

    # Require at least two independent pixel signals to agree before boosting the score.
    agreeing = sum(v >= AGREE_THRESHOLD for v in pixel_scores.values())
    prob = evidence * 1.15 if agreeing >= 2 else evidence

    if exif_info["ai_markers"]:
        prob = max(prob, 0.92)
    elif exif_info["camera_present"]:
        # Camera metadata is supporting evidence of authenticity, not proof.
        prob = prob * 0.8

    image_manipulation_prob = float(np.clip(prob, 0.02, 0.98))

    return {
        "dimensions": f"{w}x{h}",
        "ela_score": round(ela_score, 4),
        "fft_anomaly": round(fft_anomaly, 4),
        "noise_anomaly": round(noise_anomaly, 4),
        "metadata_risk": round(exif_info["metadata_risk"], 4),
        "image_manipulation_prob": round(image_manipulation_prob, 4),
        "agreeing_signals": agreeing,
        "raw": {"rgb_correlation": round(rgb_corr, 4)},
        "exif": exif_info,
        "ela_heatmap": ela_map,
        "fft_spectrum": fft_map,
    }