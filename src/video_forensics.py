from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np


def _load_face_cascade() -> cv2.CascadeClassifier | None:
    data_mod = getattr(cv2, "data", None)
    haarcascades_dir = getattr(data_mod, "haarcascades", None) if data_mod is not None else None
    if not haarcascades_dir:
        return None
    cascade_path = os.path.join(haarcascades_dir, "haarcascade_frontalface_default.xml")
    if not os.path.isfile(cascade_path):
        return None
    cascade = cv2.CascadeClassifier(cascade_path)
    return None if cascade.empty() else cascade


def analyze_video(video_path: str, max_frames: int = 36) -> dict[str, Any]:
    """Detect deepfake flicker, sharpness jumps, AND over-denoised AI video generation."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "error": "Unable to open video file.",
            "frames_analyzed": 0,
            "duration_sec": 0.0,
            "fps": 0.0,
            "video_manipulation_prob": 0.5,
            "temporal_flicker": 0.5,
            "sharpness_variance": 0.5,
            "face_detection_ratio": 0.0,
            "timestamps": [],
            "anomaly_scores": [],
            "sample_frames": [],
        }

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if (raw_fps > 0.0 and not np.isnan(raw_fps)) else 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
    step = max(1, total_frames // max_frames) if total_frames > 0 else 1

    face_cascade = _load_face_cascade()
    timestamps: list[float] = []
    frame_scores: list[float] = []
    log_laps: list[float] = []
    diffs: list[float] = []
    smooth_ratios: list[float] = []
    sample_frames: list[tuple[float, np.ndarray]] = []

    prev_gray: np.ndarray | None = None
    prev_log_lap: float | None = None
    prev_diff: float | None = None
    faces_found = 0
    sampled = 0

    def _process_frame(frame_bgr: np.ndarray, idx: int) -> None:
        nonlocal prev_gray, prev_log_lap, prev_diff, faces_found, sampled

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized_rgb = cv2.resize(frame_rgb, (320, 180), interpolation=cv2.INTER_AREA)
        gray_u8 = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
        gray_f32 = gray_u8.astype(np.float32)

        lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
        log_lap = float(np.log1p(max(lap_var, 0.0)))
        log_laps.append(log_lap)

        # Measure AI over-denoising (high edge contrast with abnormally low flat-region sensor grain)
        hp = gray_f32 - cv2.GaussianBlur(gray_f32, (3, 3), 0)
        gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(gx * gx + gy * gy)
        flat_mask = edge_mag < float(np.percentile(edge_mag, 45))
        flat_grain = float(np.std(hp[flat_mask])) if np.any(flat_mask) else float(np.std(hp))
        strong_edge = float(np.percentile(edge_mag, 90)) + 1e-6
        smooth_ratios.append(strong_edge / (flat_grain * 45.0 + 1.0))

        if face_cascade is not None:
            try:
                faces = face_cascade.detectMultiScale(gray_u8, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
                if len(faces) > 0:
                    faces_found += 1
            except cv2.error:
                pass

        if prev_gray is not None:
            frame_diff = float(np.mean(np.abs(gray_f32 - prev_gray)))
            diffs.append(frame_diff)
        else:
            frame_diff = 0.0

        sharp_jump = abs(log_lap - prev_log_lap) if prev_log_lap is not None else 0.0
        diff_jump = abs(frame_diff - prev_diff) if prev_diff is not None else 0.0

        sharp_jump_norm = float(np.clip((sharp_jump - 0.38) / 1.7, 0.0, 1.0))
        diff_jump_norm = float(np.clip((diff_jump - 4.8) / 13.5, 0.0, 1.0))
        ai_smooth_norm = float(np.clip((smooth_ratios[-1] - 1.55) / 2.2, 0.0, 1.0))
        local_score = float(np.clip(max(0.55 * sharp_jump_norm + 0.45 * diff_jump_norm, ai_smooth_norm) + 0.08, 0.05, 1.0))

        ts = round(idx / fps, 2)
        timestamps.append(ts)
        frame_scores.append(round(local_score, 4))

        if len(sample_frames) < 4 and sampled % max(1, max_frames // 4) == 0:
            sample_frames.append((ts, resized_rgb))

        prev_gray = gray_f32
        prev_log_lap = log_lap
        prev_diff = frame_diff
        sampled += 1

    if total_frames <= 0 or total_frames <= 600:
        idx = 0
        while sampled < max_frames:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if idx % step == 0:
                _process_frame(frame_bgr, idx)
            idx += 1
        if duration_sec == 0.0 and idx > 0:
            duration_sec = idx / fps
    else:
        frame_idx = 0
        while sampled < max_frames and frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            _process_frame(frame_bgr, frame_idx)
            frame_idx += step

    cap.release()

    if sampled == 0:
        return {
            "error": "No frames could be decoded from video.",
            "frames_analyzed": 0,
            "duration_sec": round(duration_sec, 2),
            "fps": round(fps, 2),
            "video_manipulation_prob": 0.5,
            "temporal_flicker": 0.5,
            "sharpness_variance": 0.5,
            "face_detection_ratio": 0.0,
            "timestamps": [],
            "anomaly_scores": [],
            "sample_frames": [],
        }

    diff_arr = np.asarray(diffs, dtype=np.float64) if diffs else np.asarray([0.0], dtype=np.float64)
    log_lap_arr = np.asarray(log_laps, dtype=np.float64)

    sharp_jumps = np.abs(np.diff(log_lap_arr)) if len(log_lap_arr) > 1 else np.asarray([0.0])
    sharpness_variance = float(np.clip((float(np.percentile(sharp_jumps, 90)) - 0.42) / 1.7 + 0.12, 0.06, 1.0))

    diff_burst = float(np.percentile(diff_arr, 95) - np.percentile(diff_arr, 50))
    diff_jerks = np.abs(np.diff(diff_arr)) if len(diff_arr) > 1 else np.asarray([0.0])
    temporal_flicker = float(
        np.clip(
            0.55 * float(np.clip((diff_burst - 8.5) / 13.5, 0.0, 1.0))
            + 0.45 * float(np.clip((float(np.percentile(diff_jerks, 95)) - 6.5) / 13.5, 0.0, 1.0))
            + 0.12,
            0.06,
            1.0,
        )
    )

    ai_video_smoothness = float(np.clip((float(np.median(smooth_ratios)) - 1.55) / 2.1 + 0.10, 0.06, 1.0))

    # Flag if EITHER temporal deepfake flicker OR smooth diffusion generation is strong
    flicker_branch = 0.50 * temporal_flicker + 0.50 * sharpness_variance
    video_prob = float(np.clip(max(flicker_branch, ai_video_smoothness), 0.05, 0.98))

    return {
        "frames_analyzed": sampled,
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 2),
        "face_detection_ratio": round(float(faces_found / sampled), 4),
        "temporal_flicker": round(temporal_flicker, 4),
        "sharpness_variance": round(sharpness_variance, 4),
        "video_manipulation_prob": round(video_prob, 4),
        "timestamps": timestamps,
        "anomaly_scores": frame_scores,
        "sample_frames": sample_frames,
    }