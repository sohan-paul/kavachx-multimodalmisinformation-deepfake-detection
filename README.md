# 🛡️ KavachX

### Multimodal Misinformation & Deepfake Detection System

**An explainable, zero-API forensic engine that analyzes images, videos, audio, and text claims to detect synthetic media, spliced images, and out-of-context (OOC) misinformation.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Fusion-orange.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#-license)

**Quick links:** [⚡ Run in Google Colab](https://colab.research.google.com/drive/1BldlJ3YWqMS6yZNkFHhp2mxrp8_qh1K6?usp=sharing) · [📊 Evaluation Results](#-evaluation-results) · [🛠️ Windows Setup](#️-local-setup-windows) · [🍎 macOS](#-macos-setup) · [🐧 Linux / Kali](#-linux--kali-linux-setup)

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Local Setup (Windows)](#️-local-setup-windows)
3. [macOS Setup](#-macos-setup)
4. [Linux / Kali Linux Setup](#-linux--kali-linux-setup)
5. [Running on Google Colab](#-running-on-google-colab)
6. [Evaluation Results](#-evaluation-results)
7. [Key Features](#-key-features)
8. [How It Works](#️-how-it-works)
9. [Repository Structure](#-repository-structure)
10. [Limitations](#️-limitations)
11. [Deploying on Render](#-deploying-on-render)
12. [API Reference](#-api-reference)
13. [Hackathon Context](#-hackathon-context)
14. [Team](#-team)
15. [License](#-license)

---

## 🌟 Overview

Most detection tools wrap a paid black-box API and return a single number such as `"Fake: 84%"`. They also fail on a common misinformation pattern: a **real, unedited photo** reposted with a **false caption**. Standalone image detectors mark the photo as authentic and miss the deception entirely.

KavachX addresses both problems:

- It inspects each media type with **transparent forensic signals**, not a hidden model.
- It checks **image and caption together** for out-of-context misuse, using EXIF dates and live web evidence.
- It returns a **0–100 authenticity score**, a verdict, and **visual evidence** (heatmaps, spectrograms, frame timelines) so a reviewer can see why.
- It runs with **no paid API keys**.

---

## 🛠️ Local Setup (Windows)

**Requirements:** Python 3.11, Git, and PowerShell. Visual Studio Code is optional but recommended.

### 1. Clone the repository

Open PowerShell and run:

```powershell
git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
cd kavachx-multimodalmisinformation-deep-fake-detection
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

When it's active, your prompt shows `(.venv)` at the start.

> If PowerShell blocks the activation script with a message about execution policies, run this once, then try the activation command again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Start the web application

```powershell
python -m uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Press `Ctrl+C` in the terminal to stop the server.

### Using Visual Studio Code

If you prefer a graphical editor, you can run the same steps inside VS Code.

1. **Open the project.** Choose **File → Open Folder**, then select the `kavachx-multimodalmisinformation-deep-fake-detection` folder.
2. **Open a terminal.** Choose **Terminal → New Terminal**. It opens in the project folder and uses PowerShell by default.
3. **Select the Python interpreter.** Press `Ctrl+Shift+P`, type **Python: Select Interpreter**, and choose the `.venv` option. If it doesn't appear, choose **Enter interpreter path** and select `.venv\Scripts\python.exe` inside the project folder.
4. **Confirm the environment.** The terminal prompt should show `(.venv)`. If it doesn't, close the terminal, open a new one, and run the activation command from step 2.
5. **Run steps 3 and 4 above** in the VS Code terminal.
6. **Open the app.** Click the `http://127.0.0.1:8000` link in the terminal, or hold `Ctrl` and click it. You can also paste the address into your browser.
7. **Stop the server** by clicking in the terminal and pressing `Ctrl+C`.

> **Tip:** If VS Code asks whether to install recommended Python extensions, accept. The Python extension is what provides the interpreter selection and the terminal activation.

### 5. (Optional) Rebuild the model

The trained model is already committed. To retrain it, you need your own labeled media:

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
   ```powershell
   python evaluation/build_dataset.py
   python evaluation/train_and_benchmark.py
   ```

The `test_files/` folder and `manifest.csv` are excluded from Git on purpose. Do not commit private or copyrighted media.

### 6. (Optional) Generate demo samples

```powershell
python sample_data/generate_samples.py
```

---

## 🍎 macOS Setup

**Requirements:** Python 3.11 and Git.

- **Python 3.11:** download it from [python.org](https://www.python.org/downloads/), or run `brew install python@3.11` if you use [Homebrew](https://brew.sh/).
- **Git:** run `git --version` in Terminal. If Git is missing, macOS offers to install the Command Line Tools. You can also run `xcode-select --install`.

### 1. Clone the repository

```bash
git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
cd kavachx-multimodalmisinformation-deep-fake-detection
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

When the environment is active, your terminal prompt shows `(.venv)` at the start.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the web application

```bash
python -m uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Press `Control+C` in the terminal to stop the server.

### Using Visual Studio Code on macOS

1. **Open the project:** choose **File → Open Folder**, then select the project folder.
2. **Open a terminal:** choose **Terminal → New Terminal**.
3. **Select the interpreter:** press `Cmd+Shift+P`, choose **Python: Select Interpreter**, and pick the `.venv` option.
4. Run steps 3 and 4 above in the VS Code terminal.

### Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python3` | Install Python 3.11 from python.org or Homebrew, then open a new Terminal window. |
| `command not found: uvicorn` or `No module named uvicorn` | Make sure `(.venv)` appears in your prompt, then run `pip install -r requirements.txt` again. |
| `Permission denied` when activating | Run `chmod +x .venv/bin/activate`, then `source .venv/bin/activate` again. |
| Port 8000 already in use | Change the port, for example `--port 8001`, and open that address instead. |

---

## 🐧 Linux / Kali Linux Setup

**Requirements:** Python 3.11, Git, and a terminal. These steps work on Ubuntu, Debian, and Kali Linux.

### 1. Install Python 3.11, Git, and the venv tools

**Ubuntu / Debian / Kali:**
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git ffmpeg
python3 --version
```

If `python3 --version` shows something older than 3.11, install Python 3.11 with [pyenv](https://github.com/pyenv/pyenv) or use a newer distribution release, then check the version again.

> **Kali and recent Debian users:** these systems block `pip install` into the system Python to protect the operating system. Always install packages inside the virtual environment in step 3, as shown below. Don't use `sudo pip install` or `--break-system-packages`.

### 2. Clone the repository

```bash
git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
cd kavachx-multimodalmisinformation-deep-fake-detection
```

### 3. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

When it's active, your prompt shows `(.venv)`. Every `pip` and `python` command must run with this prompt visible.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the web application

```bash
python -m uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Press `Ctrl+C` in the terminal to stop the server.

### Using Visual Studio Code on Linux

Install VS Code and its Python extension, then follow the same steps as the Windows and macOS sections: **File → Open Folder**, **Terminal → New Terminal**, and **Python: Select Interpreter** (choose `.venv/bin/python`). Run steps 4 and 5 in the VS Code terminal.

### Troubleshooting

| Problem | Fix |
|---|---|
| `externally-managed-environment` error | You're installing outside the virtual environment. Activate `.venv` first, then run `pip install -r requirements.txt`. |
| `No module named venv` | Run `sudo apt install -y python3-venv`, then create the environment again. |
| `command not found: uvicorn` | Make sure `(.venv)` appears in your prompt, then run the install step again. |
| Port 8000 already in use | Use another port, such as `--port 8001`, and open that address. |
| Video or audio analysis fails | Install FFmpeg: `sudo apt install -y ffmpeg`. |

---

## ☁️ Running on Google Colab

Google Colab runs KavachX in the cloud, so you don't need to install anything on your computer.

**Open the shared notebook:** [⚡ Run in Google Colab](YOUR_COLAB_LINK_HERE)

**Or set it up yourself:**

**Step 1: Open a new notebook.** Go to [colab.research.google.com](https://colab.research.google.com), choose **New notebook**, and set **Runtime → Change runtime type → Python 3**. A CPU runtime is enough.

**Step 2: Clone and install.** Paste this into the first cell and run it:

```python
!git clone https://github.com/sohan-paul/kavachx-multimodalmisinformation-deep-fake-detection.git
%cd kavachx-multimodalmisinformation-deep-fake-detection
!pip install -q -r requirements.txt
```

**Step 3: (Optional) Generate the demo samples.** Paste this into a new cell:

```python
!python sample_data/generate_samples.py
```

**Step 4: Start the server and get a public link.** KavachX runs on port 8000, so it needs a tunnel. This example uses [ngrok](https://ngrok.com/), which has a free plan. Create an account, copy your auth token, and replace `YOUR_NGROK_TOKEN` below:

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

> **Tip:** Colab sessions end when idle, and the public link stops working when the session ends. Run the notebook again to get a new link.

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

## 🔬 Key Features

| Feature | Description |
|---|---|
| **Multimodal analysis** | Accepts any combination of image, video, audio, and text claim. |
| **Cross-modal OOC check** | Flags a real-looking photo paired with a claim that conflicts with its metadata or with live fact-check language. |
| **Explainable output** | Error Level Analysis (ELA) heatmap, 2D FFT spectrum, video anomaly timeline, audio spectrogram, and per-signal breakdown. |
| **Graceful partial input** | The fusion layer works with one modality or several. Failed modalities are excluded, with a warning, instead of distorting the score. |
| **Zero paid APIs** | Live fact-checking uses DuckDuckGo's HTML search and the Wikipedia API. No keys are required. |
| **Built-in demo samples** | Five one-click scenarios show authentic, manipulated, and out-of-context cases. |

---

## ⚙️ How It Works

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

> The evaluation photos and videos are **not** included in this repository. See [Limitations](#️-limitations) and [Local Setup (Windows)](#️-local-setup-windows).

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

## 🚀 Deploying on Render

KavachX can be deployed on [Render](https://render.com/) as a Web Service.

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
