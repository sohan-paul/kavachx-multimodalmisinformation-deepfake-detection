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
7. **Stop the server** by clicking in the terminal and pressing
