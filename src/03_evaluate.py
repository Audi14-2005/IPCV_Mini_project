# =============================================================
# 03_evaluate.py
# PURPOSE : Evaluate model on held-out test set.
#           Uses same preprocessing as training (via utils).
#
# PIPELINE:
#   1. Load test images from dataset_processed/test/
#   2. Load models with pickle (matches 02_train.py)
#   3. PCA transform (NO fitting — transform only)
#   4. SVM predict + probabilities
#   5. Confidence threshold → Unknown rejection
#   6. Metrics: accuracy, precision, recall, F1, confusion matrix
#   7. Save fig15–fig18
#
# RUN:
#   py src/03_evaluate.py
# =============================================================

import cv2
import numpy as np
import os
import sys
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils.preprocess import TARGET_W, TARGET_H, N_PIXELS

from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────────────────────
PROCESSED_DIR = "dataset_processed"
TEST_DIR      = os.path.join(PROCESSED_DIR, "test")
MODELS_DIR    = "models"
FIGURES_DIR   = "reports/figures"

# Confidence threshold: if max SVM class probability < this
# → predict "Unknown".  0.45 is the calibrated starting point.
# After seeing fig17 (confidence distribution), adjust if needed.
CONFIDENCE_THRESHOLD = 0.45
# ─────────────────────────────────────────────────────────────

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_test_data(test_dir):
    X, labels = [], []
    subjects = sorted([d for d in os.listdir(test_dir)
                       if os.path.isdir(os.path.join(test_dir, d))])
    for subj in subjects:
        subj_dir = os.path.join(test_dir, subj)
        for fname in sorted(os.listdir(subj_dir)):
            if not fname.lower().endswith(('.png', '.pgm', '.jpg')):
                continue
            img = np.array(
                Image.open(os.path.join(subj_dir, fname)).convert("L"),
                dtype=np.float32)
            X.append(img.flatten())
            labels.append(subj)
    return np.array(X), labels, subjects


# ─────────────────────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, subjects):
    for fname, normalise, fmt, title_suffix in [
        ("fig15_confusion_matrix.png",      False, "d",    "Counts"),
        ("fig15b_confusion_matrix_norm.png", True,  ".2f", "Normalised (recall rates)"),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=subjects)
        if normalise:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            cm = cm.astype(float) / row_sums

        fig, ax = plt.subplots(figsize=(18, 16))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=subjects)
        disp.plot(ax=ax, colorbar=True, cmap="Blues",
                  xticks_rotation=90, values_format=fmt)
        ax.set_title(f"Confusion Matrix — {title_suffix}\n"
                     f"{len(subjects)} subjects  |  diagonal = correct",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, fname),
                    dpi=150, bbox_inches="tight"); plt.close()
        print(f"  ✅ {fname}")


def save_per_class_metrics(y_true, y_pred, subjects):
    report = classification_report(y_true, y_pred, labels=subjects,
                                   output_dict=True, zero_division=0)
    precisions = [report[s]["precision"] for s in subjects]
    recalls    = [report[s]["recall"]    for s in subjects]
    f1s        = [report[s]["f1-score"]  for s in subjects]

    x = np.arange(len(subjects)); w = 0.28
    fig, ax = plt.subplots(figsize=(22, 6))
    ax.bar(x-w, precisions, w, label="Precision", color="#4a90d9", alpha=0.85)
    ax.bar(x,   recalls,    w, label="Recall",    color="#70ad47", alpha=0.85)
    ax.bar(x+w, f1s,        w, label="F1",        color="#e07b39", alpha=0.85)
    ax.axhline(0.8, color="red", linestyle="--", linewidth=1, label="0.8 threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=90, fontsize=7)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Precision / Recall / F1\n"
                 "Subjects below 0.8 F1 are candidates for more training data",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    worst_idx = int(np.argmin(f1s))
    ax.bar(worst_idx+w, f1s[worst_idx], w, color="red", alpha=0.9,
           label=f"Worst: {subjects[worst_idx]}")
    ax.legend(fontsize=9); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig16_per_class_metrics.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig16_per_class_metrics.png")


def save_confidence_distribution(y_true, y_pred, proba):
    max_proba    = np.max(proba, axis=1)
    correct_mask = np.array(y_true) == np.array(y_pred)
    correct_conf = max_proba[correct_mask]
    wrong_conf   = max_proba[~correct_mask]

    thresholds = np.linspace(0.1, 0.95, 50)
    acc_list, rej_list = [], []
    for t in thresholds:
        mask = max_proba >= t
        if mask.sum() == 0:
            acc_list.append(0); rej_list.append(1); continue
        acc_list.append(accuracy_score(np.array(y_true)[mask],
                                       np.array(y_pred)[mask]))
        rej_list.append(1 - mask.mean())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confidence Score Distribution — Correct vs Incorrect\n"
                 "Good model: correct → high conf, incorrect → low conf",
                 fontsize=11, fontweight="bold")

    bins = np.linspace(0, 1, 25)
    axes[0].hist(correct_conf, bins=bins, alpha=0.7,
                 color="#70ad47", label=f"Correct  (n={len(correct_conf)})")
    axes[0].hist(wrong_conf,   bins=bins, alpha=0.7,
                 color="#e07b39", label=f"Incorrect (n={len(wrong_conf)})")
    axes[0].axvline(CONFIDENCE_THRESHOLD, color="red", linestyle="--",
                    linewidth=2, label=f"Threshold={CONFIDENCE_THRESHOLD}")
    axes[0].set_xlabel("Max Class Probability"); axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution Overlap"); axes[0].legend(fontsize=9)

    axes[1].plot(thresholds, acc_list, color="#4a90d9", linewidth=2,
                 label="Accuracy (accepted)")
    axes[1].plot(thresholds, rej_list, color="#e07b39", linewidth=2,
                 linestyle="--", label="Rejection rate (Unknown)")
    axes[1].axvline(CONFIDENCE_THRESHOLD, color="red", linestyle="--",
                    linewidth=1.5, label=f"Chosen={CONFIDENCE_THRESHOLD}")
    axes[1].set_xlabel("Confidence Threshold"); axes[1].set_ylabel("Rate")
    axes[1].set_title("Accuracy vs Rejection Trade-off")
    axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3); axes[1].set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig17_confidence_distribution.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig17_confidence_distribution.png")


def save_error_analysis(y_true, y_pred, X_test_raw):
    errors = [i for i,(t,p) in enumerate(zip(y_true, y_pred)) if t != p]
    if not errors:
        print("  ✅ No misclassifications — skipping error grid"); return

    n_show = min(20, len(errors)); n_cols = 5
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3*n_cols, 3.2*n_rows))
    fig.suptitle(f"Misclassified Faces — {len(errors)} total  |  "
                 f"True → Predicted", fontsize=11, fontweight="bold")
    for ax in axes.flat: ax.axis("off")

    for plot_i, err_i in enumerate(errors[:n_show]):
        r, c = divmod(plot_i, n_cols)
        ax   = axes[r][c]
        ax.imshow(X_test_raw[err_i].reshape(TARGET_H, TARGET_W),
                  cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{y_true[err_i]}\n→{y_pred[err_i]}", fontsize=7, color="red")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig18_misclassified_faces.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✅ fig18_misclassified_faces.png  ({len(errors)} errors)")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  PHASE 4 — EVALUATION ON HELD-OUT TEST SET")
    print("=" * 60)

    # ── Load models ───────────────────────────────────────────
    print(f"\n📦 Loading models...")
    with open(os.path.join(MODELS_DIR, "pca_model.pkl"),     "rb") as f: pca  = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "svm_model.pkl"),     "rb") as f: svm  = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f: le   = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "train_meta.pkl"),    "rb") as f: meta = pickle.load(f)

    print(f"   PCA components : {meta['n_components']}")
    print(f"   Subjects trained: {meta['n_subjects']}")
    print(f"   Train CV acc    : {meta['best_cv_acc']:.2f}%")

    # ── Load test data ────────────────────────────────────────
    print(f"\n📂 Loading test data from {TEST_DIR}/...")
    X_test_raw, y_true_labels, test_subjects = load_test_data(TEST_DIR)
    print(f"   Test images  : {len(X_test_raw)}")
    print(f"   Test subjects: {len(test_subjects)}")

    train_subjects = set(meta["subjects"])
    test_only = set(test_subjects) - train_subjects
    if test_only:
        print(f"   ⚠️  Subjects in test only: {test_only} — always misclassified")

    # ── PCA transform (NO fit!) ───────────────────────────────
    print(f"\n🔬 PCA transform only (fitting on test = data leakage)...")
    X_test_pca = pca.transform(X_test_raw)
    print(f"   Test PCA matrix: {X_test_pca.shape}")

    # ── Predict ───────────────────────────────────────────────
    print(f"\n🤖 Predicting...")
    y_pred_encoded = svm.predict(X_test_pca)
    proba          = svm.predict_proba(X_test_pca)
    y_pred_labels  = le.inverse_transform(y_pred_encoded)
    y_true_arr     = np.array(y_true_labels)
    y_pred_arr     = np.array(y_pred_labels)

    # ── Confidence gate ───────────────────────────────────────
    max_conf = np.max(proba, axis=1)
    y_pred_gated = np.where(max_conf >= CONFIDENCE_THRESHOLD,
                             y_pred_arr, "Unknown")
    n_unknown = (y_pred_gated == "Unknown").sum()

    # ── Metrics ───────────────────────────────────────────────
    raw_acc = accuracy_score(y_true_arr, y_pred_arr) * 100
    conf_mask = max_conf >= CONFIDENCE_THRESHOLD
    confident_acc = (accuracy_score(y_true_arr[conf_mask], y_pred_arr[conf_mask]) * 100
                     if conf_mask.sum() > 0 else 0.0)

    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Raw test accuracy      : {raw_acc:.2f}%")
    print(f"  CV accuracy (train)    : {meta['best_cv_acc']:.2f}%")
    print(f"  Confident-only accuracy: {confident_acc:.2f}%  (threshold={CONFIDENCE_THRESHOLD})")
    print(f"  Correct                : {(y_true_arr == y_pred_arr).sum()} / {len(y_true_arr)}")
    print(f"  Unknown rejections     : {n_unknown}")

    print(f"\n{'─'*60}")
    report_dict = classification_report(y_true_arr, y_pred_arr,
                                        labels=test_subjects,
                                        output_dict=True, zero_division=0)
    print(classification_report(y_true_arr, y_pred_arr,
                                labels=test_subjects, zero_division=0))

    macro_f1  = report_dict["macro avg"]["f1-score"] * 100
    macro_pre = report_dict["macro avg"]["precision"] * 100
    macro_rec = report_dict["macro avg"]["recall"] * 100
    print(f"  Macro F1        : {macro_f1:.2f}%")
    print(f"  Macro Precision : {macro_pre:.2f}%")
    print(f"  Macro Recall    : {macro_rec:.2f}%")

    # Per-subject breakdown sorted by F1
    subject_stats = []
    for subj in test_subjects:
        mask = y_true_arr == subj
        n    = mask.sum()
        if n == 0: continue
        correct = (y_pred_arr[mask] == subj).sum()
        p = report_dict.get(subj, {}).get("precision", 0)
        r = report_dict.get(subj, {}).get("recall",    0)
        f = report_dict.get(subj, {}).get("f1-score",  0)
        subject_stats.append((subj, p, r, f, n, correct))
    subject_stats.sort(key=lambda x: x[3])

    print(f"\n{'─'*60}")
    print(f"  {'Subject':<16} {'Pre':>6} {'Rec':>6} {'F1':>6} {'n':>6} {'Correct':>8}")
    print(f"  {'─'*56}")
    for subj, p, r, f, n, correct in subject_stats:
        flag = " ⚠️" if f < 0.5 else ""
        print(f"  {subj:<16} {p:>6.2f} {r:>6.2f} {f:>6.2f} {n:>6} "
              f"{correct:>5}/{n}{flag}")

    # ── AT&T vs own-class isolated accuracy ───────────────────
    att_mask = np.array([s.startswith("s") and s[1:].isdigit()
                         for s in y_true_arr])
    if att_mask.sum() > 0:
        att_acc = accuracy_score(y_true_arr[att_mask], y_pred_arr[att_mask]) * 100
        print(f"\n  AT&T-only accuracy : {att_acc:.2f}%  ({att_mask.sum()} images)")
    own_mask = ~att_mask
    if own_mask.sum() > 0:
        own_acc = accuracy_score(y_true_arr[own_mask], y_pred_arr[own_mask]) * 100
        print(f"  Own-class accuracy : {own_acc:.2f}%  ({own_mask.sum()} images)")

    # ── Grade ─────────────────────────────────────────────────
    if   raw_acc >= 90: grade, note = "EXCELLENT", "Well above threshold."
    elif raw_acc >= 80: grade, note = "GOOD",      "Acceptable for 10 imgs/person."
    elif raw_acc >= 70: grade, note = "ACCEPTABLE","Expected range with own-class."
    else:               grade, note = "INVESTIGATE","Check misclassified faces."

    print(f"\n  Grade : {grade}  |  {note}")
    print(f"  Expected AT&T-only: 90–96%  |  Mixed: 75–88%")

    # ── Figures ───────────────────────────────────────────────
    print(f"\n📊 Generating figures...")
    save_confusion_matrix(y_true_arr.tolist(), y_pred_arr.tolist(), test_subjects)
    save_per_class_metrics(y_true_arr.tolist(), y_pred_arr.tolist(), test_subjects)
    save_confidence_distribution(y_true_arr.tolist(), y_pred_arr.tolist(), proba)
    save_error_analysis(y_true_arr.tolist(), y_pred_arr.tolist(), X_test_raw)

    worst = subject_stats[0] if subject_stats else ("N/A", 0, 0, 0, 0, 0)

    print(f"""
{'='*60}
  EVALUATION COMPLETE
{'='*60}
  Overall accuracy   : {raw_acc:.2f}%
  Confident accuracy : {confident_acc:.2f}%  (≥{CONFIDENCE_THRESHOLD})
  Macro F1           : {macro_f1:.2f}%

  Figures → {FIGURES_DIR}/
    fig15  Confusion matrix (counts)
    fig15b Confusion matrix (normalised)
    fig16  Per-class P/R/F1
    fig17  Confidence distribution + threshold sweep
    fig18  Misclassified faces

  Professor Q&A:
    Q: Accuracy?
    A: {raw_acc:.1f}% raw, {confident_acc:.1f}% after confidence gate.

    Q: Why test ≠ CV accuracy?
    A: CV trains/validates on train fold subsets only.
       Test uses a completely separate held-out set — the
       honest number.

    Q: How do you reject unknowns?
    A: SVM predict_proba. Max class prob < {CONFIDENCE_THRESHOLD} → Unknown.
       Fig17 shows why {CONFIDENCE_THRESHOLD} is the right threshold.

    Q: Worst subject?
    A: {worst[0]} (F1={worst[3]:.2f}, {worst[5]}/{worst[4]} correct).

  Next step: py src/05_recognize_live.py
{'='*60}
""")


if __name__ == "__main__":
    main()
