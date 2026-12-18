from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np


def _load_face_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    return cv2.CascadeClassifier(cascade_path)


def analyze_video(video_path: str, max_frames: int = 36) -> dict[str, Any]:
    """Sample frames from a video and compute temporal flicker, sharpness, and face anomalies."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "error": "Unable to open video file.",
            "frames_analyzed": 0,
            "duration_sec": 0.0,
            "video_manipulation_prob": 0.5,
            "temporal_flicker": 0.5,
            "sharpness_variance": 0.5,
            "face_detection_ratio": 0.0,
            "timestamps": [],
            "anomaly_scores": [],
            "sample_frames": [],
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (total_frames / fps) if fps > 0 else 0.0

    step = max(1, total_frames // max_frames) if total_frames > 0 else 1
    face_cascade = _load_face_cascade()

    timestamps: list[float] = []
    frame_scores: list[float] = []
    lap_vars: list[float] = []
    sample_frames: list[tuple[float, np.ndarray]] = []

    prev_gray: np.ndarray | None = None
    diffs: list[float] = []
    faces_found = 0
    sampled = 0
    frame_idx = 0

    while sampled < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized_rgb = cv2.resize(frame_rgb, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        lap_vars.append(lap_var)

        faces = face_cascade.detectMultiScale(
            gray.astype(np.uint8),
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(28, 28),
        )
        has_face = len(faces) > 0
        if has_face:
            faces_found += 1

        if prev_gray is not None:
            frame_diff = float(np.mean(np.abs(gray - prev_gray)))
            diffs.append(frame_diff)
        else:
            frame_diff = 0.0

        # Local anomaly estimate combining sudden frame delta and edge-sharpness shift
        sharp_norm = float(np.clip(lap_var / 900.0, 0.0, 1.0))
        diff_norm = float(np.clip(frame_diff / 35.0, 0.0, 1.0))
        local_score = float(np.clip(0.55 * diff_norm + 0.45 * (1.0 - sharp_norm), 0.0, 1.0))

        ts = round(frame_idx / fps, 2) if fps > 0 else float(sampled)
        timestamps.append(ts)
        frame_scores.append(round(local_score, 4))

        if len(sample_frames) < 4 and sampled % max(1, max_frames // 4) == 0:
            sample_frames.append((ts, resized_rgb))

        prev_gray = gray
        sampled += 1
        frame_idx += step

    cap.release()

    if sampled == 0:
        return {
            "error": "No frames could be decoded from video.",
            "frames_analyzed": 0,
            "duration_sec": round(duration_sec, 2),
            "video_manipulation_prob": 0.5,
            "temporal_flicker": 0.5,
            "sharpness_variance": 0.5,
            "face_detection_ratio": 0.0,
            "timestamps": [],
            "anomaly_scores": [],
            "sample_frames": [],
        }

    diff_arr = np.asarray(diffs, dtype=np.float32) if diffs else np.asarray([0.0], dtype=np.float32)
    lap_arr = np.asarray(lap_vars, dtype=np.float32)

    temporal_flicker = float(np.clip(np.std(diff_arr) / 18.0, 0.0, 1.0))
    sharpness_variance = float(np.clip((np.std(lap_arr) / (np.mean(lap_arr) + 1e-6)) / 1.5, 0.0, 1.0))
    face_ratio = float(faces_found / sampled)

    video_prob = float(
        np.clip(
            0.45 * temporal_flicker
            + 0.35 * sharpness_variance
            + 0.20 * float(np.mean(frame_scores)),
            0.0,
            1.0,
        )
    )

    return {
        "frames_analyzed": sampled,
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 2),
        "face_detection_ratio": round(face_ratio, 4),
        "temporal_flicker": round(temporal_flicker, 4),
        "sharpness_variance": round(sharpness_variance, 4),
        "video_manipulation_prob": round(video_prob, 4),
        "timestamps": timestamps,
        "anomaly_scores": frame_scores,
        "sample_frames": sample_frames,
    }