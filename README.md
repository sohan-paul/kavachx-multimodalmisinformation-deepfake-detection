# 🛡️ KavachX

### Multimodal Misinformation & Deepfake Detection System

**A 100% self-contained, explainable forensic engine that detects synthetic media (deepfakes, spliced images, cloned voices) AND real-world Out-of-Context (OOC) misinformation across Image, Video, Audio, and Text.**

[🚀 Live Demo (Add Streamlit URL Here)](#) · [📊 Evaluation Benchmarks](#-model-evaluation--ablation-study) · [⚙️ Quick Start](#-local-setup--reproducibility)

## 🌟 Why KavachX?

Most hackathon detectors only wrap a black-box API and output a single opaque number like `"Fake: 84%"`—and they completely fail when a **real, unedited photo from 2019** is reposted with a **fake 2026 breaking-news caption**.

# KavachX solves both problems with zero external API keys:

* **True Cross-Modal Verification:** Cross-checks visual authenticity, EXIF timestamps, and live web evidence to catch **Out-of-Context (OOC)** mismatches even when the image itself is 100% authentic.

* **Explainable Forensics (XAI):** Generates visual proof—Error Level Analysis (ELA) heatmaps, 2D FFT frequency spectra, frame-by-frame video anomaly timelines, audio spectrograms, and per-feature risk attribution.

* **Modality-Dropout Resistant ML Fusion:** Uses a trained **XGBoost Late-Fusion Meta-Classifier** trained with modality dropout (`NaN` handling), allowing users to upload any combination of 1 to 4 modalities seamlessly.

* **Zero API Keys & Cloud-Ready:** Runs reliably on CPU with low memory overhead, zero rate limits, and one-click built-in demo presets.

## 🏗️ System Architecture

```
flowchart TD
    A[Multimodal User Input<br/>Image · Video · Audio · Text] --> B1[Image Forensics<br/>ELA · 2D FFT · Noise · EXIF]
    A --> B2[Video Forensics<br/>Temporal Flicker · Sharpness · Faces]
    A --> B3[Audio Forensics<br/>Spectrogram · HF Cutoff · Flatness]
    A --> B4[Text & Cross-Modal<br/>Stylometry · Live Search · TF-IDF]

    B1 --> C{Cross-Modal OOC Engine<br/>EXIF Date & Claim Conflict Check}
    B4 --> C

    B1 --> D[10-Feature Forensic Vector<br/>Native NaN Modality Support]
    B2 --> D
    B3 --> D
    C --> D

    D --> E[XGBoost Late-Fusion<br/>Meta-Classifier]
    E --> F[Calibrated Authenticity Score 0–100<br/>Risk Verdict + Feature Attribution + XAI Visuals]


```

## 🔬 Forensic & ML Pipeline Breakdown

| Modality | Module | Extracted Signals & ML Techniques | Visual Explainability (XAI) | 
| ----- | ----- | ----- | ----- | 
| **Image** | `src/image_forensics.py` | Error Level Analysis (ELA), 2D FFT high-frequency energy ratio, Laplacian noise residual variance, EXIF/AI-software signature check | Inferno ELA difference heatmap + Turbo 2D FFT spectrum | 
| **Video** | `src/video_forensics.py` | OpenCV sequential frame sampling, Haar face detection ratio, frame-to-frame temporal flicker, Laplacian sharpness variance | Frame-by-frame anomaly timeline graph + sampled keyframes | 
| **Audio** | `src/audio_forensics.py` | Bundled `ffmpeg` decoding, `scipy` spectrogram DSP, spectral flatness, neural vocoder high-frequency cutoff (>5.5 kHz), RMS envelope cadence | Magma frequency spectrogram + acoustic anomaly metrics | 
| **Text & OOC** | `src/text_crossmodal.py` | Clickbait/sensationalism stylometry, live zero-key web corroboration (DuckDuckGo + Wikipedia), TF-IDF cosine similarity, debunk markers, EXIF-vs-Claim year conflict | Highlighted risk triggers, live source links, OOC mismatch alert | 
| **Fusion** | `src/fusion_model.py` | **XGBoost Late-Fusion Meta-Classifier** trained across 6 attack profiles with 35% modality dropout | 0–100 Authenticity Score, confidence level, ranked feature attribution | 

## 📊 Model Evaluation & Ablation Study

To validate that combining modalities outperforms isolated detectors, `evaluation/train_and_benchmark.py` trains the XGBoost fusion model and benchmarks it against single-modality baselines across authentic media, manipulated images, deepfake videos, synthetic audio, fabricated claims, and Out-of-Context (OOC) pairs.

| Model Variant | ROC-AUC | F1-Score | Evaluation Focus | 
| ----- | ----- | ----- | ----- | 
| Image-Only Baseline | *See `models/metrics.json`* | *See `models/metrics.json`* | Visual artifacts only (misses OOC & audio) | 
| Video-Only Baseline | *See `models/metrics.json`* | *See `models/metrics.json`* | Temporal flicker only | 
| Audio-Only Baseline | *See `models/metrics.json`* | *See `models/metrics.json`* | Spectral voice spoofing only | 
| Text-Only Baseline | *See `models/metrics.json`* | *See `models/metrics.json`* | Stylometry & claim risk only | 
| **Multimodal Fusion (Ours)** | **Highest (See `models/roc_curve.png`)** | **Highest (See `models/ablation_chart.png`)** | **Unified 10-feature cross-modal detection** | 

## 📁 Repository Structure

```
doomsnight-multimodalmisinfo-deepfakedetection/
├── .streamlit/
│   └── config.toml                 # Dark forensic UI theme & upload config
├── src/
│   ├── __init__.py
│   ├── image_forensics.py          # ELA, 2D FFT, noise residual & EXIF engine
│   ├── video_forensics.py          # Temporal flicker & sharpness analyzer
│   ├── audio_forensics.py          # Spectral DSP & voice-spoof detector
│   ├── text_crossmodal.py          # Stylometry, live web search & OOC checker
│   └── fusion_model.py             # XGBoost late-fusion inference & XAI attribution
├── evaluation/
│   └── train_and_benchmark.py      # Model training, ablation study & plot generator
├── models/
│   ├── fusion_meta_model.joblib    # Trained XGBoost late-fusion classifier
│   ├── metrics.json                # Saved Precision, Recall, F1, ROC-AUC metrics
│   ├── ablation_chart.png          # Single-modality vs. multimodal comparison
│   ├── roc_curve.png               # Multi-curve ROC-AUC plot
│   └── confusion_matrix.png        # Fusion confusion matrix
├── sample_data/
│   ├── generate_samples.py         # Reproducible generator for 5 demo scenarios
│   └── demo_cases.json             # One-click presets loaded by the web app
├── app.py                          # Streamlit interactive forensic dashboard
├── requirements.txt                # Pinned Python dependencies
└── README.md


```

## ⚙️ Local Setup & Reproducibility

```
# 1. Clone the repository
git clone https://github.com/sohan-paul/doomsnight-multimodalmisinfo-deepfakedetection.git
cd doomsnight-multimodalmisinfo-deepfakedetection

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Re-train the fusion model & regenerate benchmark plots
python evaluation/train_and_benchmark.py

# 5. (Optional) Regenerate built-in demo test samples
python sample_data/generate_samples.py

# 6. Launch the web application
streamlit run app.py


```

## 🏆 Hackathon Context

This project was built for **DOOMSNIGHT ML SPRINT 2026** *(14–20 December 2026)*, organized by **Google Developer Groups On Campus, Netaji Subhash Engineering College (GDG On Campus NSEC)**.

* **Track:** Tier 3 (Hard) — *Doom's Protocol*

* **Problem Statement 04:** **Multimodal Misinformation & Deepfake Detection System**

  > *"The increasing use of AI-generated content and manipulated images, videos, and text has made identifying misinformation increasingly difficult. Detecting fabricated information and verifying content authenticity across multiple media formats remains a major challenge."*

## 👥 Team Members

| Name | Role | GitHub / Contact | 
| ----- | ----- | ----- | 
| **Sohan Paul** | ML Architecture, Forensic Pipelines & Full-Stack Deployment | [@sohan-paul](https://github.com/sohan-paul) | 
| **\[Friend's Name Here\]** | Feature Engineering, Evaluation & Presentation | *Add GitHub / LinkedIn* | 
