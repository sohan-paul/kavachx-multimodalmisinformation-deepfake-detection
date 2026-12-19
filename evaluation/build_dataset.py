from __future__ import annotations

import csv
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_forensics import analyze_audio
from src.fusion_model import FEATURE_NAMES, extract_feature_vector
from src.image_forensics import analyze_image
from src.video_forensics import analyze_video

MANIFEST = ROOT / "evaluation" / "manifest.csv"
OUT_CSV = ROOT / "evaluation" / "real_features.csv"


def build() -> None:
    rows = []
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            if rec["label"] not in ("0", "1"):
                continue

            image_res = video_res = audio_res = None

            if rec.get("image_path"):
                with Image.open(ROOT / rec["image_path"]) as im:
                    image_res = analyze_image(im)

            if rec.get("video_path"):
                video_res = analyze_video(str(ROOT / rec["video_path"]))

            # Videos carry their own audio track, so use the video file when no separate audio file is given.
            audio_src = rec.get("audio_path") or rec.get("video_path")
            if audio_src:
                audio_res = analyze_audio(str(ROOT / audio_src))

            vec, active, _ = extract_feature_vector(image_res, video_res, audio_res, None)
            if not active:
                print(f"Skipped {rec['group']}: no usable modality")
                continue

            row = {"label": rec["label"], "group": rec["group"], "modalities": "|".join(active)}
            for name, value in zip(FEATURE_NAMES, vec[0]):
                row[name] = "" if value != value else float(value)
            rows.append(row)

    fieldnames = ["label", "group", "modalities"] + FEATURE_NAMES
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n0 = sum(r["label"] == "0" for r in rows)
    n1 = sum(r["label"] == "1" for r in rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV} (authentic={n0}, manipulated={n1})")


if __name__ == "__main__":
    build()