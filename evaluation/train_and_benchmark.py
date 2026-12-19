from __future__ import annotations

import csv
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
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fusion_model import FEATURE_NAMES

MODELS_DIR = ROOT_DIR / "models"
DATA_CSV = ROOT_DIR / "evaluation" / "real_features.csv"

# Column groups per modality. Text includes cross-modal mismatch, which needs an image.
MODALITY_COLS = {
    "Image-Only": [0, 1, 2, 3],
    "Video-Only": [4, 5],
    "Audio-Only": [6, 7],
    "Text-Only": [8, 9],
    "Multimodal Fusion (Ours)": list(range(len(FEATURE_NAMES))),
}

MODALITY_BLOCKS = [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9]]


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, groups = [], [], []
    with open(DATA_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vals = [np.nan if row[n] == "" else float(row[n]) for n in FEATURE_NAMES]
            X.append(vals)
            y.append(int(row["label"]))
            groups.append(row["group"])
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(groups)


def apply_modality_dropout(x: np.ndarray, seed: int, rate: float = 0.35) -> np.ndarray:
    """Mask all but one or two modality blocks on a fraction of rows, to mimic partial uploads."""
    rng = np.random.default_rng(seed)
    x_out = x.copy()
    for i in range(len(x_out)):
        if rng.random() < rate:
            keep = rng.choice(len(MODALITY_BLOCKS), size=int(rng.integers(1, 3)), replace=False)
            for b, cols in enumerate(MODALITY_BLOCKS):
                if b not in keep:
                    x_out[i, cols] = np.nan
    return x_out


def mask_to(x: np.ndarray, cols: list[int]) -> np.ndarray:
    """Hide every feature outside cols. Used for single-modality baselines on the same rows."""
    x_out = x.copy()
    hide = [i for i in range(x.shape[1]) if i not in cols]
    x_out[:, hide] = np.nan
    return x_out


def score(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        # The number judges care most about: real files wrongly flagged as manipulated.
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
    }


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("#161F2B")
    ax.tick_params(colors="#E6EDF3")
    ax.xaxis.label.set_color("#E6EDF3")
    ax.yaxis.label.set_color("#E6EDF3")
    ax.title.set_color("#00E5A0")
    for spine in ax.spines.values():
        spine.set_color("#30363D")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, groups = load_dataset()
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    print(f"Loaded {len(y)} rows: authentic={n0}, manipulated={n1}, groups={len(set(groups))}")
    if min(n0, n1) < 50:
        print("WARNING: fewer than 50 rows in one class. Results will not be reliable.")

    # Split by group so that files from the same source never appear in both train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(X, y, groups))
    assert not set(groups[tr_idx]) & set(groups[te_idx]), "Group leakage between train and test"

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    X_te = apply_modality_dropout(X_te, seed=7)  # test with partial inputs too, like real uploads
    if len(set(y_te)) < 2:
        raise SystemExit("Test split has only one class. Add more data.")

    X_aug = np.vstack([X_tr, apply_modality_dropout(X_tr, seed=99)])
    y_aug = np.concatenate([y_tr, y_tr])

    fusion = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    fusion.fit(X_aug, y_aug)
    joblib.dump(fusion, MODELS_DIR / "fusion_meta_model.joblib")

    results: dict[str, dict[str, float]] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, cols in MODALITY_COLS.items():
        if name.startswith("Multimodal"):
            probs = fusion.predict_proba(X_te)[:, 1]
        else:
            # Same rows and same training procedure, with other modalities hidden.
            clf = XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=42,
            )
            clf.fit(mask_to(X_aug, cols), y_aug)
            probs = clf.predict_proba(mask_to(X_te, cols))[:, 1]

        results[name] = score(y_te, probs)
        fpr, tpr, _ = roc_curve(y_te, probs)
        roc_data[name] = (fpr, tpr, results[name]["roc_auc"])

    fusion_probs = fusion.predict_proba(X_te)[:, 1]
    cm = confusion_matrix(y_te, (fusion_probs >= 0.5).astype(int), labels=[0, 1])

    payload = {
        "data_source": "real files via evaluation/build_dataset.py",
        "rows_total": int(len(y)),
        "rows_train": int(len(y_tr)),
        "rows_test": int(len(y_te)),
        "groups_total": int(len(set(groups))),
        "class_counts": {"authentic": n0, "manipulated": n1},
        "fusion_metrics": results["Multimodal Fusion (Ours)"],
        "ablation": results,
        "confusion_matrix": cm.tolist(),
        "feature_importances": {
            FEATURE_NAMES[i]: round(float(v), 4) for i, v in enumerate(fusion.feature_importances_)
        },
        "notes": "Threshold 0.5 is uncalibrated. Calibrate before matching app verdict bars.",
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # ROC plot
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#0B1117")
    _style(ax)
    for (name, (fpr, tpr, auc)), col in zip(roc_data.items(), ["#8B949E", "#58A6FF", "#D29922", "#BC8CFF", "#00E5A0"]):
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=col, linewidth=3.0 if "Fusion" in name else 1.6)
    ax.plot([0, 1], [0, 1], "--", color="#484F58", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC: Multimodal Fusion vs. Single-Modality Baselines")
    ax.legend(facecolor="#0B1117", edgecolor="#30363D", labelcolor="#E6EDF3", loc="lower right")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "roc_curve.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5.5, 4.8), facecolor="#0B1117")
    _style(ax)
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks([0, 1], labels=["Authentic", "Manipulated"])
    ax.set_yticks([0, 1], labels=["Authentic", "Manipulated"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Multimodal Fusion Confusion Matrix")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="#0B1117", fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "confusion_matrix.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Ablation bar chart
    labels = list(results.keys())
    f1_vals = [results[k]["f1"] for k in labels]
    auc_vals = [results[k]["roc_auc"] for k in labels]
    xs = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor="#0B1117")
    _style(ax)
    ax.bar(xs - w / 2, f1_vals, w, label="F1", color="#58A6FF")
    ax.bar(xs + w / 2, auc_vals, w, label="ROC-AUC", color="#00E5A0")
    ax.set_xticks(xs, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_title("Ablation: Single-Modality vs. Multimodal Fusion")
    ax.legend(facecolor="#0B1117", edgecolor="#30363D", labelcolor="#E6EDF3")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "ablation_chart.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("Done. Fusion metrics:", json.dumps(results["Multimodal Fusion (Ours)"], indent=2))


if __name__ == "__main__":
    main()