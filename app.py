from __future__ import annotations

import base64
import io
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from src.audio_forensics import analyze_audio
from src.fusion_model import DEFAULT_MODEL_PATH, HIGH_RISK_BAR, SUSPICIOUS_BAR, predict_fusion
from src.image_forensics import analyze_image
from src.text_crossmodal import analyze_text_and_crossmodal
from src.video_forensics import analyze_video

ROOT_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT_DIR / "templates" / "index.html"
SAMPLE_DIR = ROOT_DIR / "sample_data"
DEMO_MANIFEST_PATH = SAMPLE_DIR / "demo_cases.json"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

app = FastAPI(
    title="Kavach X // Multimodal Forensic Engine",
    version="2026.1",
    description="Zero-API local multimodal misinformation and deepfake detection system.",
)


def _succeeded(res: dict[str, Any] | None) -> bool:
    """A modality result counts only if it exists and reports no error."""
    return res is not None and res.get("error") is None


def _ndarray_to_b64_png(arr: np.ndarray | None) -> str | None:
    if arr is None:
        return None
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_b64_jpeg(pil_img: Image.Image) -> str:
    rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_json_safe(obj: Any) -> Any:
    """Convert numpy types for JSON. Unmeasurable values become null, never 0.0."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    return obj


def _serialize_image_res(res: dict[str, Any] | None, original_b64: str | None = None) -> dict[str, Any] | None:
    if res is None:
        return None
    out = {k: v for k, v in res.items() if k not in ("ela_heatmap", "fft_spectrum")}
    out["original_b64"] = original_b64
    out["ela_heatmap_b64"] = _ndarray_to_b64_png(res.get("ela_heatmap"))
    out["fft_spectrum_b64"] = _ndarray_to_b64_png(res.get("fft_spectrum"))
    return _to_json_safe(out)


def _serialize_video_res(res: dict[str, Any] | None) -> dict[str, Any] | None:
    if res is None:
        return None
    out = {k: v for k, v in res.items() if k != "sample_frames"}
    frames_out: list[dict[str, Any]] = []
    for ts, frame_rgb in res.get("sample_frames", []):
        frames_out.append({"timestamp": float(ts), "image_b64": _ndarray_to_b64_png(frame_rgb)})
    out["sample_frames"] = frames_out
    return _to_json_safe(out)


def _serialize_audio_res(res: dict[str, Any] | None) -> dict[str, Any] | None:
    if res is None:
        return None
    out = {k: v for k, v in res.items() if k != "spectrogram_rgb"}
    out["spectrogram_b64"] = _ndarray_to_b64_png(res.get("spectrogram_rgb"))
    return _to_json_safe(out)


def _save_temp_bytes(data: bytes, suffix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(data)
    finally:
        tmp.close()
    return tmp.name


def _classify_threat_tier(manipulation_prob: float) -> str:
    # Uses the same bars as the fusion model so the verdict and tier always agree.
    if manipulation_prob >= HIGH_RISK_BAR:
        return "CRITICAL"
    if manipulation_prob >= SUSPICIOUS_BAR:
        return "ELEVATED"
    return "NOMINAL"


def _build_unified_response(
    *,
    image_res: dict[str, Any] | None = None,
    original_img_b64: str | None = None,
    video_res: dict[str, Any] | None = None,
    audio_res: dict[str, Any] | None = None,
    text_res: dict[str, Any] | None = None,
    sample_meta: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    fusion_res = predict_fusion(
        image_res=image_res,
        video_res=video_res,
        audio_res=audio_res,
        text_res=text_res,
    )
    manip_prob = float(fusion_res.get("manipulation_prob", 0.5))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "threat_level": _classify_threat_tier(manip_prob),
        "fusion": _to_json_safe(fusion_res),
        "image": _serialize_image_res(image_res, original_img_b64),
        "video": _serialize_video_res(video_res),
        "audio": _serialize_audio_res(audio_res),
        "text": _to_json_safe(text_res),
        "sample_meta": sample_meta,
        "warnings": warnings or [],
    }


@app.get("/", response_class=HTMLResponse)
async def serve_hud() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="templates/index.html not found.")
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check() -> JSONResponse:
    metrics: dict[str, Any] = {}
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    return JSONResponse(
        {
            "status": "ARMED",
            "system": "KAVACH_X // SYS-2026",
            "xgboost_ready": DEFAULT_MODEL_PATH.exists(),
            "zero_api": True,
            "fusion_metrics": metrics.get("fusion_metrics", {}),
            "ablation": metrics.get("ablation", {}),
        }
    )


@app.get("/api/samples")
async def list_samples() -> JSONResponse:
    cases: dict[str, Any] = {}
    if DEMO_MANIFEST_PATH.exists():
        cases = json.loads(DEMO_MANIFEST_PATH.read_text(encoding="utf-8"))
    return JSONResponse({"cases": cases})


@app.post("/api/scan/image")
async def scan_image(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    tmp_path = _save_temp_bytes(raw, suffix)
    try:
        with Image.open(tmp_path) as pil_img:
            pil_copy = pil_img.copy()
        img_res = analyze_image(pil_copy)
        orig_b64 = _pil_to_b64_jpeg(pil_copy)
        return JSONResponse(_build_unified_response(image_res=img_res, original_img_b64=orig_b64))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image analysis failed: {exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/scan/video")
async def scan_video(
    file: UploadFile = File(...),
    extract_audio: bool = Form(default=True),
) -> JSONResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    tmp_path = _save_temp_bytes(raw, suffix)
    warnings: list[str] = []
    try:
        vid_res = analyze_video(tmp_path)
        if not _succeeded(vid_res):
            raise HTTPException(
                status_code=400,
                detail=f"Video could not be analyzed: {vid_res.get('error')}",
            )

        aud_res = None
        if extract_audio:
            candidate = analyze_audio(tmp_path)
            if _succeeded(candidate):
                aud_res = candidate
            else:
                warnings.append(f"Audio skipped: {candidate.get('error')}")

        return JSONResponse(
            _build_unified_response(video_res=vid_res, audio_res=aud_res, warnings=warnings)
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Video analysis failed: {exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/scan/text")
async def scan_text(
    text: str = Form(...),
    enable_live_search: bool = Form(default=True),
) -> JSONResponse:
    clean = text.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Text claim cannot be empty.")
    try:
        txt_res = analyze_text_and_crossmodal(
            clean,
            image_result=None,
            enable_live_search=enable_live_search,
        )
        return JSONResponse(_build_unified_response(text_res=txt_res))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Text verification failed: {exc}") from exc


@app.post("/api/scan/fusion")
async def scan_fusion(
    image: UploadFile | None = File(default=None),
    video: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    text: str = Form(default=""),
    enable_live_search: bool = Form(default=True),
) -> JSONResponse:
    img_res = None
    orig_b64 = None
    vid_res = None
    aud_res = None
    txt_res = None
    warnings: list[str] = []
    temp_files: list[str] = []

    try:
        if image is not None and image.filename:
            raw = await image.read()
            if raw:
                tmp_img = _save_temp_bytes(raw, Path(image.filename).suffix or ".jpg")
                temp_files.append(tmp_img)
                with Image.open(tmp_img) as pil_img:
                    pil_copy = pil_img.copy()
                img_res = analyze_image(pil_copy)
                orig_b64 = _pil_to_b64_jpeg(pil_copy)

        if video is not None and video.filename:
            raw = await video.read()
            if raw:
                tmp_vid = _save_temp_bytes(raw, Path(video.filename).suffix or ".mp4")
                temp_files.append(tmp_vid)
                candidate_vid = analyze_video(tmp_vid)
                if _succeeded(candidate_vid):
                    vid_res = candidate_vid
                else:
                    warnings.append(f"Video skipped: {candidate_vid.get('error')}")

        if audio is not None and audio.filename:
            raw = await audio.read()
            if raw:
                tmp_aud = _save_temp_bytes(raw, Path(audio.filename).suffix or ".wav")
                temp_files.append(tmp_aud)
                candidate_aud = analyze_audio(tmp_aud)
                if _succeeded(candidate_aud):
                    aud_res = candidate_aud
                else:
                    warnings.append(f"Audio skipped: {candidate_aud.get('error')}")

        if text.strip():
            txt_res = analyze_text_and_crossmodal(
                text.strip(),
                image_result=img_res,
                enable_live_search=enable_live_search,
            )

        if img_res is None and vid_res is None and aud_res is None and txt_res is None:
            raise HTTPException(
                status_code=400,
                detail="No usable input. Provide an image, a video, audio, or text that can be analyzed.",
            )

        return JSONResponse(
            _build_unified_response(
                image_res=img_res,
                original_img_b64=orig_b64,
                video_res=vid_res,
                audio_res=aud_res,
                text_res=txt_res,
                warnings=warnings,
            )
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Multimodal fusion failed: {exc}") from exc
    finally:
        for path in temp_files:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


@app.post("/api/demo/{mode}")
async def run_demo_sample(mode: str, enable_live_search: bool = True) -> JSONResponse:
    """One-click demo loader using local sample_data/ assets."""
    mode = mode.lower().strip()

    if mode == "image":
        path = SAMPLE_DIR / "manipulated_deepfake_sample.jpg"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Sample image not found. Run sample_data/generate_samples.py.")
        with Image.open(path) as pil_img:
            pil_copy = pil_img.copy()
        img_res = analyze_image(pil_copy)
        return JSONResponse(
            _build_unified_response(
                image_res=img_res,
                original_img_b64=_pil_to_b64_jpeg(pil_copy),
                sample_meta={"label": "SAMPLE // SPLICED AI-TAGGED IMAGE", "file": path.name},
            )
        )

    if mode == "video":
        path = SAMPLE_DIR / "suspicious_deepfake_clip.mp4"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Sample video not found. Run sample_data/generate_samples.py.")
        vid_res = analyze_video(str(path))
        if not _succeeded(vid_res):
            raise HTTPException(status_code=400, detail=f"Sample video could not be analyzed: {vid_res.get('error')}")
        return JSONResponse(
            _build_unified_response(
                video_res=vid_res,
                sample_meta={"label": "SAMPLE // TEMPORAL FLICKER DEEPFAKE CLIP", "file": path.name},
            )
        )

    if mode == "text":
        claim = (
            "BREAKING!! Shocking leaked 2026 flood disaster footage exposed from downtown — "
            "share immediately before mainstream media deletes it!!"
        )
        txt_res = analyze_text_and_crossmodal(
            claim,
            image_result=None,
            enable_live_search=enable_live_search,
        )
        return JSONResponse(
            _build_unified_response(
                text_res=txt_res,
                sample_meta={"label": "SAMPLE // VIRAL MISINFORMATION CLAIM", "text": claim},
            )
        )

    if mode == "fusion":
        img_path = SAMPLE_DIR / "authentic_news_photo.jpg"
        if not img_path.exists():
            raise HTTPException(status_code=404, detail="Sample photo not found. Run sample_data/generate_samples.py.")
        claim = (
            "BREAKING!! Shocking leaked 2026 flood disaster photo from downtown — "
            "share immediately before deleted!!"
        )
        with Image.open(img_path) as pil_img:
            pil_copy = pil_img.copy()
        img_res = analyze_image(pil_copy)
        txt_res = analyze_text_and_crossmodal(
            claim,
            image_result=img_res,
            enable_live_search=enable_live_search,
        )
        return JSONResponse(
            _build_unified_response(
                image_res=img_res,
                original_img_b64=_pil_to_b64_jpeg(pil_copy),
                text_res=txt_res,
                sample_meta={
                    "label": "SAMPLE // OUT-OF-CONTEXT ATTACK (2019 PHOTO + 2026 CLAIM)",
                    "file": img_path.name,
                    "text": claim,
                },
            )
        )

    if mode == "fusion_auth":
        img_path = SAMPLE_DIR / "authentic_news_photo.jpg"
        aud_path = SAMPLE_DIR / "authentic_audio_sample.wav"
        if not img_path.exists() or not aud_path.exists():
            raise HTTPException(status_code=404, detail="Authentic samples not found.")
        claim = "Municipal engineering team completed routine drainage inspection in August 2019."
        with Image.open(img_path) as pil_img:
            pil_copy = pil_img.copy()
        img_res = analyze_image(pil_copy)
        aud_res = analyze_audio(str(aud_path))
        warnings: list[str] = []
        if not _succeeded(aud_res):
            warnings.append(f"Audio skipped: {aud_res.get('error')}")
            aud_res = None
        txt_res = analyze_text_and_crossmodal(
            claim,
            image_result=img_res,
            enable_live_search=False,
        )
        return JSONResponse(
            _build_unified_response(
                image_res=img_res,
                original_img_b64=_pil_to_b64_jpeg(pil_copy),
                audio_res=aud_res,
                text_res=txt_res,
                sample_meta={
                    "label": "SAMPLE // AUTHENTIC BASELINE (LOW FALSE-POSITIVE CHECK)",
                    "file": f"{img_path.name} + {aud_path.name}",
                    "text": claim,
                },
                warnings=warnings,
            )
        )

    raise HTTPException(status_code=404, detail=f"Unknown demo mode: {mode}")