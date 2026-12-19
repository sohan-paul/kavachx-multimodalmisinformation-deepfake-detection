from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

# ---- Settings. Tune only after testing on real phone clips and AI clips. ----
N_WINDOWS = 6        # number of short clips sampled from the video
WINDOW_LEN = 8       # consecutive frames per clip (flicker needs consecutive frames)
PROC_W, PROC_H = 320, 180
STREAM_LIMIT = 900   # frames to read when the container reports no frame count


def _nan_result(error: str, duration: float = 0.0, fps: float = 0.0) -> dict[str, Any]:
    nan = float("nan")
    return {
        "error": error,
        "frames_analyzed": 0,
        "duration_sec": round(duration, 2),
        "fps": round(fps, 2),
        "video_manipulation_prob": nan,
        "temporal_flicker": nan,
        "sharpness_variance": nan,
        "motion_normalized_jerk": nan,
        "face_detection_ratio": 0.0,
        "timestamps": [],
        "anomaly_scores": [],
        "sample_frames": [],
    }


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


def _read_windows(cap: cv2.VideoCapture, total: int) -> list[list[tuple[int, np.ndarray]]]:
    """Return N_WINDOWS runs of WINDOW_LEN consecutive frames, spread across the video."""
    windows: list[list[tuple[int, np.ndarray]]] = []
    if total > WINDOW_LEN + 1:
        starts = np.linspace(0, total - WINDOW_LEN - 1, N_WINDOWS).astype(int)
        for s in starts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(s))
            frames: list[tuple[int, np.ndarray]] = []
            for i in range(WINDOW_LEN):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append((int(s) + i, frame))
            if len(frames) >= 3:
                windows.append(frames)
    else:
        stream: list[np.ndarray] = []
        while len(stream) < STREAM_LIMIT:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            stream.append(frame)
        if len(stream) >= WINDOW_LEN:
            starts = np.linspace(0, len(stream) - WINDOW_LEN, N_WINDOWS).astype(int)
            for s in starts:
                s = int(s)
                windows.append([(s + i, stream[s + i]) for i in range(WINDOW_LEN)])
    return windows


def analyze_video(video_path: str) -> dict[str, Any]:
    """Measure consecutive-frame flicker, motion-normalized jerk, and sharpness jumps."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return _nan_result("Unable to open video file.")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if raw_fps > 0 else 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total > 0 else 0.0

    windows = _read_windows(cap, total)
    cap.release()

    if len(windows) < 2:
        return _nan_result("Not enough decodable frames.", duration, fps)

    face_cascade = _load_face_cascade()
    d_all, jerk_all, sharp_all, lum_all = [], [], [], []
    timestamps: list[float] = []
    anomaly_scores: list[float] = []
    samples: list[tuple[float, np.ndarray]] = []
    faces_hit = 0
    n_frames = 0

    for frames in windows:
        grays, lap_logs, means, ts_local = [], [], [], []
        for idx, frame in frames:
            small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            grays.append(gray)
            lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            lap_logs.append(float(np.log1p(max(lap, 0.0))))
            means.append(float(gray.mean()))
            ts = round(idx / fps, 2)
            ts_local.append(ts)
            n_frames += 1

            if len(samples) < 4:
                samples.append((ts, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

            if face_cascade is not None:
                faces = face_cascade.detectMultiScale(
                    gray.astype(np.uint8), scaleFactor=1.15, minNeighbors=4, minSize=(28, 28)
                )
                faces_hit += int(len(faces) > 0)

        stack = np.stack(grays)
        # Differences between CONSECUTIVE frames only
        d = np.abs(np.diff(stack, axis=0)).mean(axis=(1, 2))
        jerk = np.abs(np.diff(d)) if d.size > 1 else np.zeros(1)
        sharp = np.abs(np.diff(lap_logs))
        lum = np.abs(np.diff(means))

        d_all.append(d)
        jerk_all.append(jerk)
        sharp_all.append(sharp)
        lum_all.append(lum)

        # One timeline point per consecutive pair (frame i vs frame i-1)
        for i in range(len(sharp)):
            timestamps.append(ts_local[i + 1])
            point = 0.5 * np.clip((sharp[i] - 0.45) / 1.5, 0.0, 1.0) + \
                    0.5 * np.clip((lum[i] - 2.0) / 5.0, 0.0, 1.0)
            anomaly_scores.append(round(float(point), 4))

    d_cat = np.concatenate(d_all)
    jerk_cat = np.concatenate(jerk_all)
    sharp_cat = np.concatenate(sharp_all)
    lum_cat = np.concatenate(lum_all)

    # Motion-normalized jerk: real motion is jerky too, so divide by the motion level
    jerk_ratio = float(np.median(jerk_cat)) / (float(np.median(d_cat)) + 1.0)
    sharp_p90 = float(np.percentile(sharp_cat, 90))
    lum_p90 = float(np.percentile(lum_cat, 90))

    s_jerk = float(np.clip((jerk_ratio - 0.35) / 1.0, 0.0, 1.0))
    s_sharp = float(np.clip((sharp_p90 - 0.45) / 1.5, 0.0, 1.0))
    s_lum = float(np.clip((lum_p90 - 2.0) / 5.0, 0.0, 1.0))

    # Weighted average, not max(): one noisy signal alone should not flag a video
    video_prob = 0.4 * s_jerk + 0.3 * s_sharp + 0.3 * s_lum

    face_ratio = faces_hit / max(n_frames, 1)

    return {
        "error": None,
        "frames_analyzed": n_frames,
        "duration_sec": round(duration, 2),
        "fps": round(fps, 2),
        "face_detection_ratio": round(face_ratio, 4),
        "temporal_flicker": round(s_lum, 4),
        "sharpness_variance": round(s_sharp, 4),
        "motion_normalized_jerk": round(s_jerk, 4),
        "video_manipulation_prob": round(float(np.clip(video_prob, 0.0, 1.0)), 4),
        "raw": {
            "jerk_ratio": round(jerk_ratio, 4),
            "sharp_p90": round(sharp_p90, 4),
            "lum_p90": round(lum_p90, 4),
            "motion_median": round(float(np.median(d_cat)), 4),
        },
        "timestamps": timestamps,
        "anomaly_scores": anomaly_scores,
        "sample_frames": samples,
    }