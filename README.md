# 🛡️ KavachX

### Multimodal Misinformation & Deepfake Detection System

**An explainable, zero-API forensic engine that analyzes images, videos, audio, and text claims to detect synthetic media, spliced images, and out-of-context (OOC) misinformation.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Fusion-orange.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#-license)

**Quick links:** [🚀 Live Demo](https://kavach-x.onrender.com) · [⚡ Run in Google Colab](YOUR_COLAB_LINK_HERE) · [📊 Evaluation Results](#-evaluation-results) · [🛠️ Local Setup](#️-local-setup)

> **Note:** The live demo runs on Render's free tier, so the first request after a period of inactivity can take up to a minute while the service wakes up.

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [How It Works](#-how-it-works)
4. [Repository Structure](#-repository-structure)
5. [Evaluation Results](#-evaluation-results)
6. [Limitations](#-limitations)
7. [Local Setup](#️-local-setup)
8. [Running on Google Colab](#-running-on-google-colab)
9. [Deploying on Render](#-deploying-on-render)
10. [API Reference](#-api-reference)
11. [Hackathon Context](#-hackathon-context)
12. [Team](#-team)

---

## 🌟 Overview

Most detection tools wrap a paid black-box API and return a single number such as `"Fake: 84%"`. They also fail on a common misinformation pattern: a **real, unedited photo** reposted with a **false caption**. Standalone image detectors mark the photo as authentic and miss the deception entirely.

KavachX addresses both problems:

- It inspects each media type with **transparent forensic signals**, not a hidden model.
- It checks **image and caption together** for out-of-context misuse, using EXIF dates and live web evidence.
- It returns a **0–100 authenticity score**, a verdict, and **visual evidence** (heatmaps, spectrograms, frame timelines) so a reviewer can see why.
- It runs with **no paid API keys**.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Multimodal analysis** | Accepts any combination of image, video, audio, and text claim. |
| **Cross-modal OOC check** | Flags a real-looking photo paired with a claim that conflicts with its metadata or with live fact-check language. |
| **Explainable output** | Error Level Analysis (ELA) heatmap, 2D FFT spectrum, video anomaly timeline, audio spectrogram, and per-signal breakdown. |
| **Graceful partial input** | The fusion layer works with one modality or several. Failed modalities are excluded, with a warning, instead of distorting the score. |
| **Zero paid APIs** | Live fact-checking uses DuckDuckGo's HTML search and the Wikipedia API. No keys are required. |
| **Built-in demo samples** | Five one-click scenarios show authentic, manipulated, and out-of-context cases. |

---

## 🔬 How It Works

```mermaid
flowchart TD
    A[User input: Image / Video / Audio / Text] --> B1[Image forensics<br/>ELA · 2D FFT · noise · EXIF]
    A --> B2[Video forensics<br/>consecutive-frame flicker · sharpness · brightness]
    A --> B3[Audio forensics<br/>spectral flatness · HF energy · loudness cadence · pitch]
    A --> B4[Text analysis<br/>stylometry · live search · debunk language]

    B1 --> C{Cross-modal OOC check<br/>EXIF date vs. claimed date<br/>authentic image + debunk caption}
    B4 --> C

    B1 --> D[Modality probabilities]
    B2 --> D
    B3 --> D
    B4 --> D
    C --> D

    D --> E[Weighted average of available modalities]
    D --> F[XGBoost late-fusion model<br/>10 features, NaN for missing inputs]
    E --> G[Blend: 50% model · 50% modality average]
    F --> G
    G --> H[Authenticity score 0–100<br/>Verdict + confidence + feature signals]
```

### Verdict thresholds

| Manipulation probability | Threat level | Verdict |
|---|---|---|
| ≥ 0.65 | CRITICAL | High Risk: Likely Manipulated / Misinformation |
| 0.45 – 0.65 | ELEVATED | Suspicious: Manual Verification Recommended |
| < 0.45 | NOMINAL | Likely Authentic |

The authenticity score is `(1 − manipulation probability) × 100`.

### Forensic modules

| Modality | Module | Signals used |
|---|---|---|
| **Image** | `src/image_forensics.py` | ELA compression spikes, 2D FFT high-frequency ratio and peaks, noise and over-smoothing measures, EXIF camera and AI-generator metadata |
| **Video** | `src/video_forensics.py` | Flicker and brightness jumps between **consecutive** frames, sharpness jumps, motion-normalized jerk, faces detected (reported only) |
| **Audio** | `src/audio_forensics.py` | Spectral flatness on speech frames, high-frequency energy share, loudness cadence, pitch variation across voiced frames (measured and reported) |
| **Text & OOC** | `src/text_crossmodal.py` | Sensational wording, all-caps and punctuation patterns, keyword coverage in live sources, debunk language, EXIF-vs-claimed year conflict |
| **Fusion** | `src/fusion_model.py` | Averaging across modalities, XGBoost meta-classifier with modality-dropout training, OOC override floor |

**Fusion feature vector (10 features):** image ELA, image FFT, image noise, EXIF metadata risk, video flicker, video sharpness, audio spectral flatness, audio high-frequency cutoff, text misinformation probability, cross-modal mismatch score.

Missing modalities are stored as `NaN`. The model handles them natively, and the averaging step ignores them.

---

## 📁 Repository Structure

```
kavachx-multimodalmisinformation-deep-fake-detection/
├── app.py                           # FastAPI backend and REST endpoints
├── templates/
│   └── index.html                   # Web interface (HUD)
├── src/
│   ├── image_forensics.py           # ELA, FFT, noise, and EXIF analysis
│   ├── video_forensics.py           # Frame-to-frame flicker and sharpness analysis
│   ├── audio_forensics.py           # Spectral, cadence, and pitch analysis
│   ├── text_crossmodal.py           # Stylometry, live evidence, and OOC check
│   └── fusion_model.py              # Feature vector, fusion, and verdicts
├── evaluation/
│   ├── build_dataset.py             # Extracts features from labeled media
│   ├── train_and_benchmark.py       # Group-based training, benchmarks, and plots
│   └── real_features.csv            # Feature table built from the evaluation set
├── models/
│   ├── fusion_meta_model.joblib     # Trained XGBoost fusion model
│   ├── metrics.json                 # Evaluation metrics and ablation results
│   ├── roc_curve.png                # ROC comparison plot
│   ├── confusion_matrix.png         # Fusion confusion matrix
│   └── ablation_chart.png           # Single-modality vs. fusion chart
├── sample_data/
│   ├── generate_samples.py          # Generates demo media
│   └── demo_cases.json              # Demo scenario definitions
├── requirements.txt                 # Python dependencies
├── .gitignore
└── README.md
```

> The evaluation photos and videos are **not** included in this repository. See [Limitations](#-limitations) and [Local Setup](#️-local-setup).

---

## 📊 Evaluation Results

These results come from a **preliminary test** on a small, self-collected dataset. They are a first check, not a statistically reliable benchmark.

**Dataset:** 41 labeled files (17 authentic, 24 manipulated), split into 39 groups. The split is group-based, so files from the same source never appear in both training and test sets.

| Metric (multimodal fusion) | Value |
|---|---|
| Accuracy | 0.60 |
| Precision | 0.67 |
| Recall | 0.40 |
| F1-score | 0.50 |
| ROC-AUC | 0.66 |
| False positive rate | 0.20 |

The **false positive rate** (real files wrongly flagged as manipulated) is the most important number for a forensic tool. Full per-modality ablation results are in `models/metrics.json`, and the plots are in `models/`.

**What these numbers do and don't show:**

- The sample is too small to establish reliable performance. The evaluation code warns when a class has fewer than 50 samples, and this dataset falls below that threshold.
- The current model was trained on image and video features. Audio and text were not part of the training set.
- The results describe this specific collection of files, not performance in general.

---

## ⚠️ Limitations

- **Small evaluation set.** Results are preliminary. A larger, independently sourced dataset is needed before any performance claim.
- **Video detection is the weakest component.** Current generators produce smooth, consistent frames, which reduces the flicker and sharpness signals the detector relies on. Some AI-generated videos are scored as authentic.
- **Heuristic features are sensitive to processing.** Recompression (for example, WhatsApp), phone night mode, and HDR can resemble manipulation. The system is tuned to avoid flagging ordinary camera output, but this trade-off is not fully resolved.
- **Metadata is often missing.** Social platforms strip EXIF data, so missing metadata is treated as neutral, not suspicious.
- **Live text checks depend on internet access and on search results.** Without evidence, text is judged only on wording.
- **Audio and text are not in the trained model.** Their signals are used in the live score through the averaging step, but the model was trained only on image and video features.
- **Not a legal or forensic certification.** KavachX gives a probability and evidence to support human review. It should not be the sole basis for any decision about a person or publication.

---

## 🛠️ Local Setup

**Requirements:** Python 3.11, Git, and a terminal.

### 1. Clone the repository

```bash
git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
cd kavachx-multimodalmisinformation-deep-fake-detection
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the web application

```bash
python -m uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### 5. (Optional) Rebuild the model

The model is already trained and committed. To retrain it, you need your own labeled media:

1. Create a folder at `evaluation/test_files/` and add your images and videos.
2. Create `evaluation/manifest.csv` with this header and one row per file:
   ```csv
   label,group,image_path,video_path,audio_path,text
   0,phone_photo_01,evaluation/test_files/photo01.jpg,,,
   1,ai_video_01,,evaluation/test_files/ai_video01.mp4,,
   ```
   - `label`: `0` = authentic, `1` = manipulated or AI-generated.
   - `group`: files from the same original source share one group name.
3. Run:
   ```bash
   python evaluation/build_dataset.py
   python evaluation/train_and_benchmark.py
   ```

The `test_files/` folder and `manifest.csv` are excluded from Git on purpose. Do not commit copyrighted or private media.

### 6. (Optional) Generate demo samples

```bash
python sample_data/generate_samples.py
```

---

## ☁️ Running on Google Colab

Google Colab lets you run KavachX in the cloud without installing anything locally.

**Step 1: Open a new notebook.** Go to [colab.research.google.com](https://colab.research.google.com), choose **New notebook**, and set **Runtime → Change runtime type → Python 3** (a CPU runtime is enough).

**Step 2: Clone and install.** Paste this into the first cell and run it:

```python
!git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
%cd kavachx-multimodalmisinformation-deep-fake-detection
!pip install -q -r requirements.txt
```

**Step 3: (Optional) Run the forensic checks on the built-in samples.** Paste this into a new cell:

```python
!python sample_data/generate_samples.py
```

**Step 4: Start the server and get a public link.** KavachX runs on port 8000, so you need a tunnel. This example uses [ngrok](https://ngrok.com/), which has a free plan. Create an account, copy your auth token, and replace `YOUR_NGROK_TOKEN` below:

```python
!pip install -q pyngrok
import subprocess, time
from pyngrok import ngrok

ngrok.set_auth_token("YOUR_NGROK_TOKEN")
server = subprocess.Popen(
    ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
)
time.sleep(10)
public_url = ngrok.connect(8000)
print("Open this link:", public_url.public_url)
```

Click the printed link to open the KavachX interface.

**Step 5: Stop the server** when you're finished:

```python
server.terminate()
ngrok.kill()
```

> **Tip:** Colab sessions end when idle, and the public link stops working when the session ends. Generate a new link each time you run the notebook.

**Shareable notebook:** [Open in Colab](YOUR_COLAB_LINK_HERE)

---

## 🚀 Deploying on Render

KavachX is configured for a permanent deployment on [Render](https://render.com/) as a Web Service.

| Setting | Value |
|---|---|
| **Runtime** | Python 3 |
| **Build command** | `pip install -r requirements.txt` |
| **Start command** | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| **Instance type** | Free |

Render sets the `$PORT` variable automatically. No API keys or environment variables are needed.

---

## 🔌 API Reference

Interactive documentation is available at `/docs` once the server is running.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web interface |
| `GET` | `/api/health` | System status, model availability, and saved metrics |
| `GET` | `/api/samples` | Demo case definitions |
| `POST` | `/api/scan/image` | Analyze one image |
| `POST` | `/api/scan/video` | Analyze one video (with its audio track, if present) |
| `POST` | `/api/scan/text` | Analyze one text claim |
| `POST` | `/api/scan/fusion` | Analyze any combination of image, video, audio, and text |
| `POST` | `/api/demo/{mode}` | Run a demo: `image`, `video`, `text`, `fusion`, or `fusion_auth` |

**Example (macOS / Linux):**
```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8000/api/scan/image
```

**Example (Windows PowerShell):**
```powershell
curl.exe -F "file=@photo.jpg" http://127.0.0.1:8000/api/scan/image
```

Each response includes `fusion` (score, verdict, active modalities, and warnings), along with the per-modality results.

---

## 🏆 Hackathon Context

This project was built for **DOOMSNIGHT ML SPRINT 2026** (14–20 December 2026), organized by **Google Developer Groups On Campus, Netaji Subhash Engineering College (GDG On Campus NSEC)**.

- **Track:** Tier 3 (Hard): *Doom's Protocol*
- **Problem statement:** Multimodal Misinformation & Deepfake Detection System

> *"The increasing use of AI-generated content and manipulated images, videos, and text has made identifying misinformation increasingly difficult. Detecting fabricated information and verifying content authenticity across multiple media formats remains a major challenge."*

---

## 👥 Team

| Name | Role | Contact |
|---|---|---|
| **Sohan Paul** | ML architecture, forensic pipelines, and full-stack deployment | [@sohan-paul](https://github.com/sohan-paul) |
| **Roushan Kumar Yadav** | Feature engineering, evaluation, and presentation | — |

---

## 📄 License

This project is released under the MIT License. See `LICENSE` for details.
