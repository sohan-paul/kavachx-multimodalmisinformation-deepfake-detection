from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import signal
from scipy.io import wavfile


def _extract_wav_with_ffmpeg(input_path: str, target_sr: int = 16000) -> tuple[int, np.ndarray]:
    """Decode any audio/video file to mono PCM WAV using bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_path = tmp_wav.name
    tmp_wav.close()

    try:
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-y",
            "-i",
            input_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "wav",
            tmp_wav_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not os.path.exists(tmp_wav_path) or os.path.getsize(tmp_wav_path) < 44:
            raise RuntimeError("No audio track found or failed to decode audio.")
        sr, data = wavfile.read(tmp_wav_path)
    finally:
        if os.path.exists(tmp_wav_path):
            try:
                os.remove(tmp_wav_path)
            except OSError:
                pass

    return sr, data


def _load_audio_mono(audio_path: str) -> tuple[int, np.ndarray]:
    ext = os.path.splitext(audio_path)[1].lower()
    if ext == ".wav":
        try:
            sr, data = wavfile.read(audio_path)
        except Exception:
            sr, data = _extract_wav_with_ffmpeg(audio_path)
    else:
        sr, data = _extract_wav_with_ffmpeg(audio_path)

    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_val
    else:
        arr = arr.astype(np.float32)

    peak = float(np.max(np.abs(arr)) + 1e-8)
    if peak > 1.0:
        arr = arr / peak

    # Cap analysis to first 30 seconds for fast cloud execution
    max_samples = int(sr * 30)
    if len(arr) > max_samples:
        arr = arr[:max_samples]
    return int(sr), arr


def analyze_audio(audio_path: str) -> dict[str, Any]:
    """Compute spectral DSP voice-spoofing signals and an RGB spectrogram image."""
    try:
        sr, samples = _load_audio_mono(audio_path)
    except Exception as exc:
        return {
            "error": str(exc),
            "duration_sec": 0.0,
            "sample_rate": 0,
            "spectral_flatness": 0.5,
            "hf_cutoff_anomaly": 0.5,
            "envelope_jitter_anomaly": 0.5,
            "audio_manipulation_prob": 0.5,
            "spectrogram_rgb": None,
        }

    duration_sec = float(len(samples) / max(sr, 1))
    if len(samples) < 512:
        return {
            "error": "Audio clip is too short for forensic analysis.",
            "duration_sec": round(duration_sec, 2),
            "sample_rate": sr,
            "spectral_flatness": 0.5,
            "hf_cutoff_anomaly": 0.5,
            "envelope_jitter_anomaly": 0.5,
            "audio_manipulation_prob": 0.5,
            "spectrogram_rgb": None,
        }

    nperseg = min(512, len(samples))
    freqs, _, sxx = signal.spectrogram(samples, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    power = sxx + 1e-10

    # 1. Spectral flatness (vocoder/TTS audio often shows unusually smooth or metallic bands)
    geo_mean = np.exp(np.mean(np.log(power), axis=0))
    arith_mean = np.mean(power, axis=0)
    flatness = float(np.mean(geo_mean / (arith_mean + 1e-10)))
    flatness_anomaly = float(np.clip(abs(flatness - 0.14) * 3.8, 0.0, 1.0))

    # 2. High-frequency cutoff anomaly (many neural voice clones drop sharply above 5.5 kHz)
    hf_mask = freqs >= min(5500.0, sr * 0.34)
    total_energy = float(np.sum(power) + 1e-10)
    hf_energy = float(np.sum(power[hf_mask, :])) if np.any(hf_mask) else 0.0
    hf_ratio = hf_energy / total_energy
    hf_cutoff_anomaly = float(np.clip(1.0 - (hf_ratio / 0.06), 0.0, 1.0))

    # 3. Frame-level RMS envelope stability (synthetic speech often has unnaturally uniform cadence)
    frame_len = max(256, sr // 25)
    n_frames = len(samples) // frame_len
    if n_frames >= 4:
        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
        rms_cv = float(np.std(rms) / (np.mean(rms) + 1e-8))
        # Both overly flat (<0.25) and hyper-erratic (>1.4) envelopes are suspicious
        if rms_cv < 0.30:
            envelope_anomaly = float(np.clip((0.30 - rms_cv) / 0.25, 0.0, 1.0))
        else:
            envelope_anomaly = float(np.clip((rms_cv - 0.75) / 1.1, 0.0, 1.0))
    else:
        envelope_anomaly = 0.5

    audio_prob = float(
        np.clip(
            0.40 * hf_cutoff_anomaly
            + 0.35 * flatness_anomaly
            + 0.25 * envelope_anomaly,
            0.0,
            1.0,
        )
    )

    # Render spectrogram as RGB image for Streamlit
    log_spec = np.log1p(sxx * 1e5)
    log_spec = np.flipud(log_spec)
    norm_spec = cv2.normalize(log_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    resized = cv2.resize(norm_spec, (640, 260), interpolation=cv2.INTER_AREA)
    spec_rgb = cv2.cvtColor(cv2.applyColorMap(resized, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)

    return {
        "duration_sec": round(duration_sec, 2),
        "sample_rate": sr,
        "spectral_flatness": round(flatness_anomaly, 4),
        "hf_cutoff_anomaly": round(hf_cutoff_anomaly, 4),
        "envelope_jitter_anomaly": round(envelope_anomaly, 4),
        "audio_manipulation_prob": round(audio_prob, 4),
        "spectrogram_rgb": spec_rgb,
    }