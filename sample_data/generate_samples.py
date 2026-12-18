from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from scipy.io import wavfile

OUT_DIR = Path(__file__).resolve().parent


def create_authentic_image(path: Path) -> None:
    """Create a clean, uniformly compressed photo with authentic 2019 camera EXIF."""
    rng = np.random.default_rng(7)
    h, w = 360, 540
    y, x = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")

    # Smooth sky-to-landscape scene with uniform natural sensor grain
    r = np.clip(70.0 + 110.0 * (1.0 - y) + 25.0 * np.sin(x * 3.0), 0.0, 255.0)
    g = np.clip(95.0 + 95.0 * (1.0 - y) + 20.0 * np.cos(y * 4.0), 0.0, 255.0)
    b = np.clip(120.0 + 100.0 * (1.0 - y) - 35.0 * y, 0.0, 255.0)
    img_arr = np.stack([r, g, b], axis=-1)

    # Add horizon & subtle uniform camera noise
    img_arr[int(h * 0.62) :, :, 0] *= 0.65
    img_arr[int(h * 0.62) :, :, 1] *= 0.85
    img_arr[int(h * 0.62) :, :, 2] *= 0.55
    img_arr = img_arr + rng.normal(0.0, 4.5, img_arr.shape)
    img_uint8 = np.clip(img_arr, 0.0, 255.0).astype(np.uint8)

    pil_img = Image.fromarray(img_uint8, mode="RGB")
    exif = Image.Exif()
    exif[0x010F] = "Canon"  # Make
    exif[0x0110] = "EOS R6"  # Model
    exif[0x0132] = "2019:08:14 10:22:00"  # DateTime
    pil_img.save(path, format="JPEG", quality=90, exif=exif.tobytes())


def create_manipulated_image(path: Path) -> None:
    """Create a spliced image with ELA mismatch, high-frequency artifacts, and AI metadata."""
    rng = np.random.default_rng(19)
    h, w = 360, 540
    base = np.full((h, w, 3), (85.0, 110.0, 130.0), dtype=np.float64)
    base = base + rng.normal(0.0, 6.0, base.shape)
    base_img = Image.fromarray(np.clip(base, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # Save base at lower JPEG quality first so the pasted high-res patch glows in ELA
    buf = io.BytesIO()
    base_img.save(buf, format="JPEG", quality=45)
    buf.seek(0)
    recomp = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)

    # Splice a sharp, synthetic checkerboard-textured patch into the center-right
    patch_h, patch_w = 130, 170
    py, px = 110, 230
    yy, xx = np.indices((patch_h, patch_w))
    pattern = ((yy % 4 < 2) ^ (xx % 4 < 2)).astype(np.int32) * 140

    patch = np.zeros((patch_h, patch_w, 3), dtype=np.uint8)
    patch[:, :, 0] = np.clip(90 + pattern, 0, 255).astype(np.uint8)
    patch[:, :, 1] = np.clip(40 + (255 - pattern) // 2, 0, 255).astype(np.uint8)
    patch[:, :, 2] = np.clip(180 - pattern // 2, 0, 255).astype(np.uint8)
    cv2.rectangle(patch, (8, 8), (patch_w - 8, patch_h - 8), (255, 255, 255), 3)
    recomp[py : py + patch_h, px : px + patch_w] = patch

    out_img = Image.fromarray(recomp, mode="RGB")
    exif = Image.Exif()
    exif[0x0131] = "Stable Diffusion ComfyUI v2.1"  # Software
    out_img.save(path, format="JPEG", quality=98, exif=exif.tobytes())


def create_suspicious_video(path: Path) -> None:
    """Create a short browser-playable MP4 with mid-clip temporal flicker & blur jitter."""
    rng = np.random.default_rng(31)
    fps = 24
    n_frames = 60  # 2.5 seconds
    w, h = 320, 180

    raw_path = path.with_name("_raw_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to initialize.")

    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (30, 42, 56)

        cx = int(70 + i * 3.0)
        cy = 90
        cv2.circle(frame, (cx, cy), 34, (200, 180, 160), -1)
        cv2.circle(frame, (cx - 12, cy - 8), 5, (30, 30, 30), -1)
        cv2.circle(frame, (cx + 12, cy - 8), 5, (30, 30, 30), -1)
        cv2.ellipse(frame, (cx, cy + 12), (12, 6), 0, 0, 180, (60, 40, 40), 2)

        # Inject deepfake-like temporal flicker & blur/sharpen jitter between frames 20..42
        if 20 <= i <= 42:
            if i % 2 == 0:
                frame = cv2.GaussianBlur(frame, (11, 11), 0)
            else:
                jitter = rng.integers(-45, 45, size=frame.shape, dtype=np.int16)
                frame = np.clip(frame.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
                cv2.rectangle(frame, (cx - 40, cy - 40), (cx + 40, cy + 40), (0, 230, 160), 2)

        writer.write(frame)

    writer.release()

    # Re-encode to H.264 (yuv420p) via bundled ffmpeg for seamless browser playback in Streamlit
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-nostdin",
                "-y",
                "-i",
                str(raw_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0 and path.exists() and path.stat().st_size > 0:
            os.remove(raw_path)
            return
    except Exception:
        pass

    # Fallback if H.264 re-encode is unavailable
    os.replace(raw_path, path)


def create_audio_samples(synth_path: Path, auth_path: Path) -> None:
    """Create a vocoder-like synthetic WAV (hard HF cutoff + flat envelope) and a natural WAV."""
    sr = 16000
    duration = 3.0
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)

    # 1. Synthetic voice-clone proxy: narrowband harmonics (<1.8 kHz) + uniform envelope
    synth = (
        0.45 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 1320.0 * t)
    )
    synth_i16 = np.clip(synth * 28000.0, -32767.0, 32767.0).astype(np.int16)
    wavfile.write(str(synth_path), sr, synth_i16)

    # 2. Natural-like audio proxy: dynamic bursts + broadband high-frequency harmonics
    rng = np.random.default_rng(55)
    envelope = np.maximum(0.0, np.sin(2.0 * np.pi * 1.4 * t)) ** 1.5
    carrier = (
        0.35 * np.sin(2.0 * np.pi * (180.0 + 40.0 * np.sin(2.0 * np.pi * 2.1 * t)) * t)
        + 0.20 * np.sin(2.0 * np.pi * 620.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 6400.0 * t)
        + 0.18 * rng.normal(0.0, 1.0, len(t))
    )
    auth = envelope * carrier
    auth = auth / (np.max(np.abs(auth)) + 1e-8)
    auth_i16 = np.clip(auth * 28000.0, -32767.0, 32767.0).astype(np.int16)
    wavfile.write(str(auth_path), sr, auth_i16)


def create_demo_manifest(path: Path) -> None:
    """Save 5 one-click demo presets for the Streamlit interface."""
    cases = {
        "Out-of-Context News (Real 2019 Photo + Fake 2026 Claim)": {
            "description": "Authentic 2019 camera photo paired with a sensational 2026 breaking-news caption.",
            "image": "sample_data/authentic_news_photo.jpg",
            "video": None,
            "audio": None,
            "text": "BREAKING!! Shocking leaked 2026 flood disaster photo from downtown — share immediately before deleted!!",
        },
        "Manipulated / AI-Spliced Image": {
            "description": "Spliced image with ELA compression mismatch, frequency artifacts, and AI software metadata.",
            "image": "sample_data/manipulated_deepfake_sample.jpg",
            "video": None,
            "audio": None,
            "text": "Viral image claims to show an undisclosed prototype spotted today.",
        },
        "Deepfake-Style Video Clip": {
            "description": "Short video containing mid-clip temporal flicker and sharpness inconsistencies.",
            "image": None,
            "video": "sample_data/suspicious_deepfake_clip.mp4",
            "audio": None,
            "text": "",
        },
        "Synthetic Voice Clone Audio": {
            "description": "Audio sample exhibiting high-frequency vocoder cutoff and unnaturally flat RMS cadence.",
            "image": None,
            "video": None,
            "audio": "sample_data/synthetic_voice_sample.wav",
            "text": "",
        },
        "Authentic Baseline (Low False-Positive Test)": {
            "description": "Genuine 2019 photo paired with an accurate, non-sensational 2019 caption and natural audio.",
            "image": "sample_data/authentic_news_photo.jpg",
            "video": None,
            "audio": "sample_data/authentic_audio_sample.wav",
            "text": "Municipal engineering team completed routine drainage inspection in August 2019.",
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    create_authentic_image(OUT_DIR / "authentic_news_photo.jpg")
    create_manipulated_image(OUT_DIR / "manipulated_deepfake_sample.jpg")
    create_suspicious_video(OUT_DIR / "suspicious_deepfake_clip.mp4")
    create_audio_samples(
        OUT_DIR / "synthetic_voice_sample.wav",
        OUT_DIR / "authentic_audio_sample.wav",
    )
    create_demo_manifest(OUT_DIR / "demo_cases.json")
    print("Generated all demo samples in sample_data/ successfully!")


if __name__ == "__main__":
    main()