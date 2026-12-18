from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fusion_model import FEATURE_NAMES

MODELS_DIR = ROOT_DIR / "models"


def generate_benchmark_dataset(n_samples: int = 1600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a reproducible multimodal benchmark covering 6 realistic scenarios:
      - Authentic media (y=0)
      - AI/Manipulated Image (y=1)
      - Deepfake Video (y=1)
      - Cloned Voice Audio (y=1)
      - Fabricated Text Claim (y=1)
      - Out-of-Context Authentic Image + Fake Caption (y=1)
    Includes modality-dropout noise so XGBoost handles partial user uploads natively.
    """
    rng = np.random.default_rng(seed)
    n_auth = n_samples // 2
    n_fake = n_samples - n_auth

    # Authentic distribution (low-to-moderate natural compression/noise)
    x_auth = np.column_stack(
        [
            rng.beta(2.2, 5.5, n_auth),  # ela_score
            rng.beta(2.0, 5.0, n_auth),  # fft_anomaly
            rng.beta(2.2, 5.2, n_auth),  # noise_anomaly
            rng.beta(1.8, 5.0, n_auth),  # metadata_risk
            rng.beta(2.0, 5.5, n_auth),  # temporal_flicker
            rng.beta(2.2, 5.2, n_auth),  # sharpness_variance
            rng.beta(2.0, 5.5, n_auth),  # spectral_flatness
            rng.beta(2.2, 5.0, n_auth),  # hf_cutoff_anomaly
            rng.beta(2.0, 5.5, n_auth),  # text_misinfo_prob
            rng.beta(1.5, 6.5, n_auth),  # crossmodal_mismatch_score
        ]
    )
    y_auth = np.zeros(n_auth, dtype=int)

    # Fake / Misinformation subtypes (each modality carries distinct attack profiles)
    subtypes = rng.integers(0, 5, size=n_fake)
    x_fake = np.column_stack(
        [
            rng.beta(2.4, 4.8, n_fake),
            rng.beta(2.3, 4.8, n_fake),
            rng.beta(2.4, 4.8, n_fake),
            rng.beta(2.2, 4.5, n_fake),
            rng.beta(2.3, 4.8, n_fake),
            rng.beta(2.3, 4.8, n_fake),
            rng.beta(2.2, 4.8, n_fake),
            rng.beta(2.3, 4.8, n_fake),
            rng.beta(2.2, 4.8, n_fake),
            rng.beta(2.0, 5.0, n_fake),
        ]
    )

    for i, st in enumerate(subtypes):
        if st == 0:  # Manipulated / AI Image
            x_fake[i, 0] = rng.beta(6.0, 2.0)
            x_fake[i, 1] = rng.beta(5.8, 2.2)
            x_fake[i, 2] = rng.beta(5.0, 2.4)
            x_fake[i, 3] = rng.beta(5.2, 2.2)
        elif st == 1:  # Deepfake Video + subtle image artifacts
            x_fake[i, 4] = rng.beta(6.2, 2.0)
            x_fake[i, 5] = rng.beta(5.6, 2.2)
            x_fake[i, 1] = rng.beta(4.5, 2.8)
        elif st == 2:  # AI Cloned Voice Audio
            x_fake[i, 6] = rng.beta(5.8, 2.2)
            x_fake[i, 7] = rng.beta(6.2, 1.9)
        elif st == 3:  # Text Misinformation
            x_fake[i, 8] = rng.beta(6.2, 1.9)
            x_fake[i, 9] = rng.beta(4.5, 2.6)
        else:  # Out-of-Context (Real Image + Fake Caption)
            x_fake[i, 0:4] = rng.beta(2.0, 5.5, 4)  # Image looks real!
            x_fake[i, 8] = rng.beta(5.8, 2.0)
            x_fake[i, 9] = rng.beta(7.0, 1.6)  # High cross-modal conflict

    y_fake = np.ones(n_fake, dtype=int)

    x_all = np.vstack([x_auth, x_fake]).astype(np.float32)
    y_all = np.concatenate([y_auth, y_fake])

    # Shuffle
    perm = rng.permutation(len(y_all))
    return x_all[perm], y_all[perm]


def apply_modality_dropout(x: np.ndarray, seed: int = 99) -> np.ndarray:
    """Randomly mask absent modalities with NaN on 35% of training rows for partial-input robustness."""
    rng = np.random.default_rng(seed)
    x_drop = x.copy()
    groups = [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9]]
    for i in range(len(x_drop)):
        if rng.random() < 0.35:
            # Keep 1 or 2 random modalities and mask the rest
            keep_count = int(rng.integers(1, 3))
            keep_indices = rng.choice(len(groups), size=keep_count, replace=False)
            for g_idx, cols in enumerate(groups):
                if g_idx not in keep_indices:
                    x_drop[i, cols] = np.nan
    return x_drop


def _style_dark_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#161F2B")
    ax.tick_params(colors="#E6EDF3")
    ax.xaxis.label.set_color("#E6EDF3")
    ax.yaxis.label.set_color("#E6EDF3")
    ax.title.set_color("#00E5A0")
    for spine in ax.spines.values():
        spine.set_color("#30363D")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    x_full, y_all = generate_benchmark_dataset(n_samples=1600, seed=42)

    x_train_full, x_test, y_train, y_test = train_test_split(
        x_full, y_all, test_size=0.25, stratify=y_all, random_state=42
    )

    # Train final multimodal model with modality dropout so partial uploads work cleanly
    x_train_aug = np.vstack([x_train_full, apply_modality_dropout(x_train_full, seed=99)])
    y_train_aug = np.concatenate([y_train, y_train])

    fusion_model = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    fusion_model.fit(x_train_aug, y_train_aug)
    joblib.dump(fusion_model, MODELS_DIR / "fusion_meta_model.joblib")

    # Evaluate Multimodal Fusion
    fusion_probs = fusion_model.predict_proba(x_test)[:, 1]
    fusion_preds = (fusion_probs >= 0.5).astype(int)

    # Ablation Study: Single-Modality Baselines vs. Multimodal Fusion
    modality_slices = {
        "Image-Only": [0, 1, 2, 3],
        "Video-Only": [4, 5],
        "Audio-Only": [6, 7],
        "Text-Only": [8],
        "Multimodal Fusion (Ours)": list(range(len(FEATURE_NAMES))),
    }

    ablation_results: dict[str, dict[str, float]] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, cols in modality_slices.items():
        if name == "Multimodal Fusion (Ours)":
            probs = fusion_probs
            preds = fusion_preds
        else:
            clf = XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.08,
                eval_metric="logloss",
                random_state=42,
            )
            clf.fit(x_train_full[:, cols], y_train)
            probs = clf.predict_proba(x_test[:, cols])[:, 1]
            preds = (probs >= 0.5).astype(int)

        auc = float(roc_auc_score(y_test, probs))
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_curves[name] = (fpr, tpr, auc)
        ablation_results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(auc, 4),
        }

    # Save metrics.json
    cm = confusion_matrix(y_test, fusion_preds)
    metrics_payload = {
        "dataset_samples": int(len(y_all)),
        "test_samples": int(len(y_test)),
        "fusion_metrics": ablation_results["Multimodal Fusion (Ours)"],
        "ablation": ablation_results,
        "confusion_matrix": cm.tolist(),
        "feature_importances": {
            FEATURE_NAMES[i]: round(float(imp), 4)
            for i, imp in enumerate(fusion_model.feature_importances_)
        },
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Plot 1: ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#0B1117")
    _style_dark_ax(ax)
    colors = ["#8B949E", "#58A6FF", "#D29922", "#BC8CFF", "#00E5A0"]
    for (name, (fpr, tpr, auc)), col in zip(roc_curves.items(), colors):
        lw = 3.0 if "Fusion" in name else 1.6
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=col, linewidth=lw)
    ax.plot([0, 1], [0, 1], "--", color="#484F58", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-AUC: Multimodal Fusion vs. Single-Modality Baselines")
    ax.legend(facecolor="#0B1117", edgecolor="#30363D", labelcolor="#E6EDF3", loc="lower right")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "roc_curve.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Plot 2: Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.8), facecolor="#0B1117")
    _style_dark_ax(ax)
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks([0, 1], labels=["Authentic", "Manipulated"])
    ax.set_yticks([0, 1], labels=["Authentic", "Manipulated"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Multimodal Fusion Confusion Matrix")
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            text_col = "#0B1117" if val > cm.max() * 0.55 else "#F0F6FC"
            ax.text(c, r, str(val), ha="center", va="center", color=text_col, fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "confusion_matrix.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Plot 3: Ablation Bar Chart (F1 & ROC-AUC)
    labels = list(ablation_results.keys())
    f1_vals = [ablation_results[k]["f1"] for k in labels]
    auc_vals = [ablation_results[k]["roc_auc"] for k in labels]

    x_pos = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor="#0B1117")
    _style_dark_ax(ax)
    ax.bar(x_pos - width / 2, f1_vals, width, label="F1-Score", color="#58A6FF")
    ax.bar(x_pos + width / 2, auc_vals, width, label="ROC-AUC", color="#00E5A0")
    ax.set_xticks(x_pos, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Single-Modality vs. Multimodal Fusion")
    ax.legend(facecolor="#0B1117", edgecolor="#30363D", labelcolor="#E6EDF3")
    for i, (fv, av) in enumerate(zip(f1_vals, auc_vals)):
        ax.text(i - width / 2, fv + 0.02, f"{fv:.2f}", ha="center", color="#E6EDF3", fontsize=9)
        ax.text(i + width / 2, av + 0.02, f"{av:.2f}", ha="center", color="#E6EDF3", fontsize=9)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "ablation_chart.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("Training & benchmark complete!")
    print("Multimodal Fusion Metrics:", json.dumps(ablation_results["Multimodal Fusion (Ours)"], indent=2))


if __name__ == "__main__":
    main()