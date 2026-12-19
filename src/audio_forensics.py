from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

TARGET_SR = 16000
MAX_SECONDS = 30
FRAME_LEN = 512          # 32 ms at 16 kHz
HOP_LEN = 160            # 10 ms at 16 kHz
SILENCE_RMS = 1e-3       # whole-clip RMS below this = silent, so no audio evidence
ACTIVE_DB_BELOW_PEAK = 35.0  # frames quieter than (loudest frame - 35 dB) count as pauses
MIN_ACTIVE_FRAMES = 10
MIN_VOICED_FRAMES = 30   # pitch statistics need at least this many voiced frames
VOICING_THRESHOLD = 0.6  # normalized autocorrelation needed to call a frame voiced
F0_MIN, F0_MAX = 75.0, 400.0


def _failure(error: str, duration: float = 0.0, sr: int = 0) -> dict[str, Any]:
    """Same keys as a success result. Uses None, not NaN, so JSON responses don't break."""
    return {
        "error": error,
        "duration_sec": round(duration, 2),
        "sample_rate": sr,
        "spectral_flatness": None,
        "hf_cutoff_anomaly": None,
        "envelope_jitter_anomaly": None,
        "pitch_flat_anomaly": None,
        "pitch_range_semitones": None,
        "pause_ratio": None,
        "voiced_frames": 0,
        "audio_manipulation_prob": None,
        "spectrogram_rgb": None,
    }


def _load_audio_mono(audio_path: str) -> tuple[int, np.ndarray]:
    """Decode any audio or video file to mono 16 kHz PCM with the bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [
            ffmpeg_exe, "-nostdin", "-y", "-i", audio_path,
            "-vn", "-ac", "1", "-ar", str(TARGET_SR),
            "-t", str(MAX_SECONDS), "-f", "wav", tmp_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or os.path.getsize(tmp_path) < 44:
            raise RuntimeError("No audio track found, or the audio could not be decoded.")
        from scipy.io import wavfile

        _, data = wavfile.read(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr)
    return TARGET_SR, arr


def _frames(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    n = 1 + max(0, len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _active_mask(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mark frames that are speech or sound, relative to the loudest frames, so noise floors don't count."""
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    threshold = float(np.percentile(db, 95)) - ACTIVE_DB_BELOW_PEAK
    return db > threshold, rms


def _pitch_track(frames_active: np.ndarray, sr: int) -> np.ndarray:
    """Estimate the fundamental frequency (Hz) of voiced frames with autocorrelation."""
    x = frames_active - frames_active.mean(axis=1, keepdims=True)
    lag_min = int(sr / F0_MAX)
    lag_max = int(sr / F0_MIN)
    best_r = np.full(len(x), -1.0)
    best_lag = np.zeros(len(x), dtype=int)
    for lag in range(lag_min, lag_max + 1):
        a = x[:, :-lag]
        b = x[:, lag:]
        r = np.sum(a * b, axis=1)
        denom = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1)) + 1e-12
        norm = r / denom
        better = norm > best_r
        best_r[better] = norm[better]
        best_lag[better] = lag
    voiced = best_r > VOICING_THRESHOLD
    return sr / best_lag[voiced].astype(np.float64)


def analyze_audio(audio_path: str) -> dict[str, Any]:
    """Measure spectral, cadence, and pitch-variation signals on the audible parts of a clip."""
    try:
        sr, samples = _load_audio_mono(audio_path)
    except Exception as exc:
        return _failure(str(exc))

    duration = len(samples) / max(sr, 1)
    if len(samples) < 4 * FRAME_LEN:
        return _failure("Audio clip is too short for forensic analysis.", duration, sr)
    if float(np.sqrt(np.mean(samples**2))) < SILENCE_RMS:
        return _failure("Audio is silent, so it gives no evidence.", duration, sr)

    try:
        frames = _frames(samples, FRAME_LEN, HOP_LEN)
        power = np.abs(np.fft.rfft(frames * np.hanning(FRAME_LEN), axis=1)) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(FRAME_LEN, d=1.0 / sr)

        active, rms = _active_mask(frames)
        if int(active.sum()) < MIN_ACTIVE_FRAMES:
            return _failure("Too little audible content to analyze.", duration, sr)

        pa = power[active]

        # 1. Spectral flatness on audible frames only. Near 0 = tonal, near 1 = noise-like.
        geo = np.exp(np.mean(np.log(pa), axis=1))
        arith = np.mean(pa, axis=1)
        flatness = float(np.median(geo / arith))
        if flatness < 0.005:
            flat_anom = float(np.clip((0.005 - flatness) / 0.0045, 0.0, 1.0))
        elif flatness > 0.52:
            flat_anom = float(np.clip((flatness - 0.52) / 0.35, 0.0, 1.0))
        else:
            flat_anom = 0.0

        # 2. High-frequency energy share on audible frames only.
        hf_mask = freqs >= min(5500.0, sr * 0.34)
        hf_ratio = np.sum(pa[:, hf_mask], axis=1) / np.sum(pa, axis=1)
        log_hf = float(np.log10(np.median(hf_ratio) + 1e-10))
        hf_anom = float(np.clip((-log_hf - 3.8) / 2.0, 0.0, 1.0))

        # 3. Loudness cadence within speech. Very steady loudness is the only direction flagged.
        rms_a = rms[active]
        rms_cv = float(np.std(rms_a) / (np.mean(rms_a) + 1e-9))
        env_anom = float(np.clip((0.20 - rms_cv) / 0.12, 0.0, 1.0))

        # 4. Pitch variation across voiced frames. Human intonation varies; flat pitch is suspicious.
        f0 = _pitch_track(frames[active], sr)
        pitch_anom: float | None = None
        pitch_range: float | None = None
        voiced_count = int(len(f0))
        if voiced_count >= MIN_VOICED_FRAMES:
            semitones = 12.0 * np.log2(f0 / np.median(f0))
            p10, p90 = np.percentile(semitones, [10, 90])
            pitch_range = float(p90 - p10)
            pitch_anom = float(np.clip((4.0 - pitch_range) / 2.0, 0.0, 1.0))

        # Pauses are measured for reference only, not scored, because pause habits vary widely.
        pause_ratio = float(1.0 - active.mean())

        # Weighted average over the components that could be measured. Missing parts are dropped, not zeroed.
        parts = [(hf_anom, 0.35), (flat_anom, 0.25), (env_anom, 0.15)]
        if pitch_anom is not None:
            parts.append((pitch_anom, 0.25))
        audio_prob = float(sum(v * w for v, w in parts) / sum(w for _, w in parts))

        # Spectrogram for the HUD. Low frequencies at the bottom.
        log_spec = np.log1p(power.T / (float(np.median(power)) + 1e-12))
        log_spec = np.ascontiguousarray(np.flipud(log_spec))
        norm_spec = cv2.normalize(log_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        resized = cv2.resize(norm_spec, (640, 260), interpolation=cv2.INTER_AREA)
        spec_rgb = cv2.cvtColor(cv2.applyColorMap(resized, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)

    except Exception as exc:
        return _failure(f"Audio analysis failed: {exc}", duration, sr)

    return {
        "error": None,
        "duration_sec": round(duration, 2),
        "sample_rate": sr,
        "spectral_flatness": round(flat_anom, 4),
        "hf_cutoff_anomaly": round(hf_anom, 4),
        "envelope_jitter_anomaly": round(env_anom, 4),
        "pitch_flat_anomaly": None if pitch_anom is None else round(pitch_anom, 4),
        "pitch_range_semitones": None if pitch_range is None else round(pitch_range, 3),
        "pause_ratio": round(pause_ratio, 4),
        "voiced_frames": voiced_count,
        "audio_manipulation_prob": round(float(np.clip(audio_prob, 0.0, 1.0)), 4),
        "spectrogram_rgb": spec_rgb,
    }