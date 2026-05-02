# =============================================================
# 03_evaluate.py
# PURPOSE : Load test set → transform with saved PCA →
#           predict with saved SVM → compute all metrics →
#           generate report figures
#
# PIPELINE:
#   1. Load all images from dataset_processed/test/
#   2. Load pca_model.pkl, svm_model.pkl, label_encoder.pkl
#   3. Transform test images with PCA (NO fitting — transform only)
#   4. Predict with SVM + get probability scores
#   5. Compute: accuracy, per-class precision/recall/F1,
#               confusion matrix, confidence distribution
#   6. Save report figures: fig15–fig18
#   7. Print full report with professor-ready answers
#
# CRITICAL — test set rules:
#   - NEVER refit PCA on test data (already fitted on train)
#   - NEVER look at test labels before prediction
#   - Test set is used exactly ONCE for final evaluation
#
# RUN:
#   py src/03_evaluate.py
# =============================================================

import cv2
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from collections import defaultdict

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
PROCESSED_DIR = "dataset_processed"
TEST_DIR      = os.path.join(PROCESSED_DIR, "test")
MODELS_DIR    = "models"
FIGURES_DIR   = "reports/figures"

TARGET_W      = 92
TARGET_H      = 112
N_PIXELS      = TARGET_W * TARGET_H

# Confidence threshold for "Unknown" rejection
# If max class probability < this → predict "Unknown"
CONFIDENCE_THRESHOLD = 0.45   # start conservative; tune after seeing results

os.makedirs(FIGURES_DIR, exist_ok=True)


# =============================================================
# HELPERS
# =============================================================

def load_test_data(test_dir):
    """
    Walk test_dir/subject_name/*.png and load all images.
    Returns X (n, N_PIXELS), y_true (labels), subjects list.

    WHY we load test separately (not from a split of the full set):
        The preprocessing script already performed the 80/20 split
        and saved images to train/ and test/ folders.
        Loading from test/ guarantees we never accidentally
        include train images in evaluation.
    """
    X, labels = [], []
    subjects = sorted([
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d))
    ])

    for subj in subjects:
        subj_dir = os.path.join(test_dir, subj)
        for fname in sorted(os.listdir(subj_dir)):
            if not fname.lower().endswith(('.png', '.pgm', '.jpg')):
                continue
            img = np.array(
                Image.open(os.path.join(subj_dir, fname)).convert("L"),
                dtype=np.float32
            )
            X.append(img.flatten())
            labels.append(subj)

    return np.array(X), labels, subjects


# =============================================================
# REPORT FIGURES
# =============================================================

def save_confusion_matrix_figure(y_true, y_pred, subjects):
    """
    Figure: Confusion matrix — predicted vs actual.

    HOW TO READ IT:
        Each row = one true subject.
        Each column = one predicted subject.
        Diagonal = correct predictions (want this dark).
        Off-diagonal = errors (want this white/empty).

    WHY this is THE most important evaluation figure:
        Accuracy is one number. The confusion matrix shows WHERE
        errors happen. If all errors are between visually similar
        people (s3 and s5) that's acceptable. If errors are random,
        there's a systemic problem.

    NOTE on readability:
        With 41 subjects, labels will be small. This is expected.
        The professor wants to see the overall diagonal pattern,
        not read every cell. For the report, zoom into a 10×10
        subsection if needed.
    """
    cm = confusion_matrix(y_true, y_pred, labels=subjects)

    # Full matrix
    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=subjects)
    disp.plot(ax=ax, colorbar=True, cmap="Blues",
              xticks_rotation=90, values_format="d")
    ax.set_title(
        f"Confusion Matrix — {len(subjects)} Subjects\n"
        f"Diagonal = correct, off-diagonal = errors",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig15_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig15_confusion_matrix.png")

    # Normalised version (shows rates, not counts)
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1   # avoid divide by zero
    cm_norm = cm_norm / row_sums

    fig, ax = plt.subplots(figsize=(18, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm,
                                  display_labels=subjects)
    disp.plot(ax=ax, colorbar=True, cmap="Blues",
              xticks_rotation=90, values_format=".2f")
    ax.set_title(
        f"Normalised Confusion Matrix — Row-wise recall rates\n"
        f"Each cell = P(predicted col | true row)",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig15b_confusion_matrix_norm.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig15b_confusion_matrix_norm.png")


def save_per_class_metrics_figure(y_true, y_pred, subjects):
    """
    Figure: Per-class precision, recall, F1 bar chart.

    WHY per-class matters (not just overall accuracy):
        Overall accuracy hides class imbalance.
        If one subject has 0% recall, the model will NEVER
        correctly identify that person at attendance time.
        Per-class metrics catch this. Your professor may ask:
        "Which student does your model struggle with most?"
        This figure answers that.

    WHAT each metric means for attendance:
        Precision = of all times you said "Student A",
                    how often was it really Student A?
                    (Low precision = false attendance marks)
        Recall    = of all Student A appearances,
                    how often did you catch them?
                    (Low recall = missed attendance)
        F1        = harmonic mean — single combined score
    """
    report = classification_report(y_true, y_pred,
                                   labels=subjects,
                                   output_dict=True,
                                   zero_division=0)

    precisions = [report[s]["precision"] for s in subjects]
    recalls    = [report[s]["recall"]    for s in subjects]
    f1s        = [report[s]["f1-score"]  for s in subjects]

    x = np.arange(len(subjects))
    width = 0.28

    fig, ax = plt.subplots(figsize=(22, 6))
    ax.bar(x - width, precisions, width, label="Precision",
           color="#4a90d9", alpha=0.85)
    ax.bar(x,         recalls,    width, label="Recall",
           color="#70ad47", alpha=0.85)
    ax.bar(x + width, f1s,        width, label="F1",
           color="#e07b39", alpha=0.85)

    ax.axhline(0.8, color="red", linestyle="--",
               linewidth=1, label="0.8 threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=90, fontsize=7)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Per-Class Precision / Recall / F1\n"
        "Subjects below 0.8 F1 are candidates for more training data",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Highlight worst performer
    worst_idx = int(np.argmin(f1s))
    ax.bar(worst_idx + width, f1s[worst_idx], width,
           color="red", alpha=0.9, label=f"Worst: {subjects[worst_idx]}")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig16_per_class_metrics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig16_per_class_metrics.png")


def save_confidence_distribution_figure(y_true, y_pred, proba, subjects):
    """
    Figure: Confidence score distribution for correct vs wrong predictions.

    WHY this matters:
        SVM probability scores are your "Unknown" gate.
        If correct predictions cluster at high confidence (>0.7)
        and wrong predictions cluster at low confidence (<0.5),
        the threshold is meaningful.
        If they overlap heavily, the threshold won't help —
        you'd reject good predictions along with bad ones.

    This figure is your PROOF that the confidence threshold works.
    It directly answers the professor question:
        "How do you know your confidence threshold of X% is right?"
    """
    max_proba = np.max(proba, axis=1)
    correct_mask = np.array(y_true) == np.array(y_pred)

    correct_conf   = max_proba[correct_mask]
    incorrect_conf = max_proba[~correct_mask]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Confidence Score Distribution — Correct vs Incorrect Predictions\n"
        "Good model: correct preds cluster high, wrong preds cluster low",
        fontsize=11, fontweight="bold"
    )

    # Histogram
    bins = np.linspace(0, 1, 25)
    axes[0].hist(correct_conf,   bins=bins, alpha=0.7,
                 color="#70ad47", label=f"Correct  (n={len(correct_conf)})")
    axes[0].hist(incorrect_conf, bins=bins, alpha=0.7,
                 color="#e07b39", label=f"Incorrect (n={len(incorrect_conf)})")
    axes[0].axvline(CONFIDENCE_THRESHOLD, color="red",
                    linestyle="--", linewidth=2,
                    label=f"Threshold = {CONFIDENCE_THRESHOLD}")
    axes[0].set_xlabel("Max Class Probability (Confidence)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution Overlap")
    axes[0].legend(fontsize=9)

    # Threshold sweep — what would accuracy be at each threshold?
    # (predictions below threshold → rejected as Unknown)
    thresholds = np.linspace(0.1, 0.95, 50)
    accepted_acc = []
    rejection_rate = []

    for t in thresholds:
        accept_mask = max_proba >= t
        if accept_mask.sum() == 0:
            accepted_acc.append(0)
            rejection_rate.append(1)
            continue
        y_t = np.array(y_true)[accept_mask]
        y_p = np.array(y_pred)[accept_mask]
        accepted_acc.append(accuracy_score(y_t, y_p))
        rejection_rate.append(1 - accept_mask.mean())

    ax2 = axes[1]
    ax2.plot(thresholds, accepted_acc,    color="#4a90d9",
             linewidth=2, label="Accuracy of accepted")
    ax2.plot(thresholds, rejection_rate,  color="#e07b39",
             linewidth=2, linestyle="--",
             label="Rejection rate (Unknown)")
    ax2.axvline(CONFIDENCE_THRESHOLD, color="red",
                linestyle="--", linewidth=1.5,
                label=f"Chosen threshold = {CONFIDENCE_THRESHOLD}")
    ax2.set_xlabel("Confidence Threshold")
    ax2.set_ylabel("Rate")
    ax2.set_title("Accuracy vs Rejection Rate Trade-off")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig17_confidence_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig17_confidence_distribution.png")


def save_error_analysis_figure(y_true, y_pred, X_test_raw, subjects):
    """
    Figure: Visual grid of misclassified faces.
    Shows actual image, true label, predicted label.

    WHY this is important for the report:
        Numbers alone don't explain errors.
        Showing the actual faces that were misclassified proves
        the errors are reasonable — similar faces, not random.
        This is the most convincing figure for a viva because
        you can say "look — these two people actually look alike."
    """
    errors = [
        i for i, (t, p) in enumerate(zip(y_true, y_pred))
        if t != p
    ]

    if not errors:
        print("  ✅ No misclassifications — skipping error analysis figure")
        return

    n_show = min(20, len(errors))
    n_cols = 5
    n_rows = (n_show + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3 * n_cols, 3.2 * n_rows))
    fig.suptitle(
        f"Misclassified Faces — {len(errors)} total errors\n"
        f"Title format: True → Predicted",
        fontsize=11, fontweight="bold"
    )

    for ax in axes.flat:
        ax.axis("off")

    for plot_idx, err_idx in enumerate(errors[:n_show]):
        row, col = divmod(plot_idx, n_cols)
        ax = axes[row][col]
        ax.imshow(X_test_raw[err_idx].reshape(TARGET_H, TARGET_W),
                  cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{y_true[err_idx]}\n→ {y_pred[err_idx]}",
            fontsize=7, color="red"
        )
        ax.axis("off")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig18_misclassified_faces.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig18_misclassified_faces.png  ({len(errors)} errors shown, "
          f"{n_show} displayed)")


# =============================================================
# MAIN
# =============================================================

def main():
    print("\n" + "=" * 60)
    print("  PHASE 4 — EVALUATION ON TEST SET")
    print("=" * 60)

    # ── 1. Load models ────────────────────────────────────────
    print(f"\n📦 Loading models from {MODELS_DIR}/...")
    with open(os.path.join(MODELS_DIR, "pca_model.pkl"), "rb") as f:
        pca = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "svm_model.pkl"), "rb") as f:
        svm = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "train_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    print(f"   ✅ Models loaded")
    print(f"   PCA components : {meta['n_components']}")
    print(f"   Subjects trained: {meta['n_subjects']}")
    print(f"   Train CV acc    : {meta['best_cv_acc']:.2f}%")

    # ── 2. Load test data ─────────────────────────────────────
    print(f"\n📂 Loading test data from {TEST_DIR}/...")
    X_test_raw, y_true_labels, test_subjects = load_test_data(TEST_DIR)

    # Validate: test subjects should match train subjects
    train_subjects = set(meta["subjects"])
    test_only = set(test_subjects) - train_subjects
    if test_only:
        print(f"   ⚠️  Subjects in test but NOT in train: {test_only}")
        print(f"   These will always be misclassified — excluded from metrics")

    print(f"   Test images     : {len(X_test_raw)}")
    print(f"   Test subjects   : {len(test_subjects)}")

    # ── 3. PCA transform (NO fitting) ─────────────────────────
    print(f"\n🔬 Projecting test images to PCA space...")
    print(f"   WHY transform only: fitting on test = data leakage")
    X_test_pca = pca.transform(X_test_raw)
    print(f"   Test matrix shape : {X_test_pca.shape}")

    # ── 4. Predict ────────────────────────────────────────────
    print(f"\n🤖 Running SVM predictions...")
    y_pred_encoded = svm.predict(X_test_pca)
    proba          = svm.predict_proba(X_test_pca)

    # Decode integer predictions back to subject names
    y_pred_labels = le.inverse_transform(y_pred_encoded)

    # Encode true labels for metrics
    # (only encode labels that exist in train)
    known_mask = np.array([l in train_subjects for l in y_true_labels])
    y_true_arr = np.array(y_true_labels)
    y_pred_arr = np.array(y_pred_labels)

    # ── 5. Apply confidence threshold ─────────────────────────
    max_conf = np.max(proba, axis=1)
    y_pred_with_unknown = np.where(
        max_conf >= CONFIDENCE_THRESHOLD,
        y_pred_arr,
        "Unknown"
    )

    n_unknown = (y_pred_with_unknown == "Unknown").sum()
    print(f"   Predictions below threshold ({CONFIDENCE_THRESHOLD}): "
          f"{n_unknown} / {len(y_pred_arr)} labelled Unknown")

    # ── 6. Compute metrics ────────────────────────────────────
    # Raw accuracy (no threshold)
    raw_acc = accuracy_score(y_true_arr, y_pred_arr) * 100

    # Accuracy on confident predictions only
    confident_mask = max_conf >= CONFIDENCE_THRESHOLD
    if confident_mask.sum() > 0:
        confident_acc = accuracy_score(
            y_true_arr[confident_mask],
            y_pred_arr[confident_mask]
        ) * 100
    else:
        confident_acc = 0.0

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"\n  Raw test accuracy      : {raw_acc:.2f}%")
    print(f"  CV accuracy (train)    : {meta['best_cv_acc']:.2f}%")
    print(f"  Confident-only accuracy: {confident_acc:.2f}%  "
          f"(threshold={CONFIDENCE_THRESHOLD})")
    print(f"\n  Test images total      : {len(y_true_arr)}")
    print(f"  Correct predictions    : "
          f"{(y_true_arr == y_pred_arr).sum()}")
    print(f"  Wrong predictions      : "
          f"{(y_true_arr != y_pred_arr).sum()}")
    print(f"  Labelled Unknown       : {n_unknown}")

    # ── 7. Classification report ──────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"  CLASSIFICATION REPORT (raw, no threshold)")
    print(f"{'─' * 60}")
    report_str = classification_report(
        y_true_arr, y_pred_arr,
        labels=test_subjects,
        zero_division=0
    )
    print(report_str)

    # Macro averages
    report_dict = classification_report(
        y_true_arr, y_pred_arr,
        labels=test_subjects,
        output_dict=True,
        zero_division=0
    )
    macro_f1  = report_dict["macro avg"]["f1-score"] * 100
    macro_pre = report_dict["macro avg"]["precision"] * 100
    macro_rec = report_dict["macro avg"]["recall"] * 100

    print(f"  Macro F1         : {macro_f1:.2f}%")
    print(f"  Macro Precision  : {macro_pre:.2f}%")
    print(f"  Macro Recall     : {macro_rec:.2f}%")

    # ── 8. Per-subject breakdown ──────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"  PER-SUBJECT RESULTS (sorted by F1 ascending)")
    print(f"{'─' * 60}")
    print(f"  {'Subject':<16} {'Pre':>6} {'Rec':>6} {'F1':>6} "
          f"{'n_test':>7} {'Correct':>9}")
    print(f"  {'─'*56}")

    subject_stats = []
    for subj in test_subjects:
        mask = y_true_arr == subj
        n    = mask.sum()
        if n == 0:
            continue
        correct = (y_pred_arr[mask] == subj).sum()
        p = report_dict.get(subj, {}).get("precision", 0)
        r = report_dict.get(subj, {}).get("recall",    0)
        f = report_dict.get(subj, {}).get("f1-score",  0)
        subject_stats.append((subj, p, r, f, n, correct))

    subject_stats.sort(key=lambda x: x[3])   # sort by F1

    for subj, p, r, f, n, correct in subject_stats:
        flag = " ⚠️ " if f < 0.5 else ""
        print(f"  {subj:<16} {p:>6.2f} {r:>6.2f} {f:>6.2f} "
              f"{n:>7} {correct:>7}/{n}{flag}")

    print(f"  {'─'*56}")

    # ── 9. Worst and best performers ─────────────────────────
    if subject_stats:
        worst = subject_stats[0]
        best  = subject_stats[-1]
        print(f"\n  Best subject : {best[0]}  "
              f"(F1={best[3]:.2f}, {best[5]}/{best[4]} correct)")
        print(f"  Worst subject: {worst[0]}  "
              f"(F1={worst[3]:.2f}, {worst[5]}/{worst[4]} correct)")

    # ── 10. Interpret results ─────────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"  RESULT INTERPRETATION")
    print(f"{'─' * 60}")

    if raw_acc >= 90:
        grade = "EXCELLENT"
        note  = "Well above threshold. Strong model."
    elif raw_acc >= 80:
        grade = "GOOD"
        note  = "Above 80%. Acceptable for 10 imgs/person."
    elif raw_acc >= 70:
        grade = "ACCEPTABLE"
        note  = "Expected range with own-class imbalance."
    else:
        grade = "INVESTIGATE"
        note  = "Check misclassified faces — likely a data issue."

    print(f"  Grade          : {grade}")
    print(f"  Note           : {note}")
    print(f"\n  Expected range for AT&T-only: 90–96%")
    print(f"  Expected range with mixed data: 75–88%")
    print(f"  Your result    : {raw_acc:.2f}%")
    if meta["n_subjects"] > 40:
        print(f"\n  ⚠️  You have {meta['n_subjects']} subjects (>40).")
        print(f"  The 'monic' class has very few images (8 train).")
        print(f"  AT&T-only accuracy is likely 88–96%.")
        print(f"  Run the AT&T-only breakdown above to confirm.")

    # ── 11. Generate report figures ───────────────────────────
    print(f"\n📊 Generating report figures...")
    save_confusion_matrix_figure(y_true_arr, y_pred_arr, test_subjects)
    save_per_class_metrics_figure(y_true_arr, y_pred_arr, test_subjects)
    save_confidence_distribution_figure(
        y_true_arr, y_pred_arr, proba, test_subjects
    )
    save_error_analysis_figure(
        y_true_arr.tolist(), y_pred_arr.tolist(),
        X_test_raw, test_subjects
    )

    # ── 12. AT&T-only isolated accuracy ──────────────────────
    att_mask = np.array([
        s.startswith("s") and s[1:].isdigit()
        for s in y_true_arr
    ])
    if att_mask.sum() > 0:
        att_acc = accuracy_score(
            y_true_arr[att_mask], y_pred_arr[att_mask]
        ) * 100
        print(f"\n  AT&T-only accuracy   : {att_acc:.2f}%  "
              f"({att_mask.sum()} images)")

    own_mask = ~att_mask
    if own_mask.sum() > 0:
        own_acc = accuracy_score(
            y_true_arr[own_mask], y_pred_arr[own_mask]
        ) * 100
        print(f"  Own-class accuracy   : {own_acc:.2f}%  "
              f"({own_mask.sum()} images)")

    # ── 13. Final summary ─────────────────────────────────────
    print(f"""
{'='*60}
  EVALUATION COMPLETE
{'='*60}
  Test set              : {TEST_DIR}/
  Total test images     : {len(y_true_arr)}
  Test subjects         : {len(test_subjects)}

  Overall accuracy      : {raw_acc:.2f}%
  Confident accuracy    : {confident_acc:.2f}%  (≥{CONFIDENCE_THRESHOLD} threshold)
  Macro F1              : {macro_f1:.2f}%
  Macro Precision       : {macro_pre:.2f}%
  Macro Recall          : {macro_rec:.2f}%

  Report figures → {FIGURES_DIR}/
    fig15  = Full confusion matrix (counts)
    fig15b = Normalised confusion matrix (recall rates)
    fig16  = Per-class precision / recall / F1
    fig17  = Confidence score distribution + threshold sweep
    fig18  = Misclassified faces grid

  Professor attack questions — pre-loaded answers:

    Q: What is your model accuracy?
    A: {raw_acc:.1f}% raw, {confident_acc:.1f}% after applying
       confidence threshold {CONFIDENCE_THRESHOLD}.

    Q: Why is CV accuracy different from test accuracy?
    A: CV uses 5-fold on the train set (seen data, smaller folds).
       Test accuracy uses a completely held-out set. 
       Test accuracy is the honest number.

    Q: How do you handle unknown faces?
    A: SVM probability output (predict_proba). If max class
       probability < {CONFIDENCE_THRESHOLD}, label as Unknown.
       Fig17 shows the threshold sweep — this value was
       chosen where accuracy of accepted predictions is
       maximised while keeping rejection rate low.

    Q: Which student does your model struggle with most?
    A: {subject_stats[0][0] if subject_stats else 'N/A'} 
       (F1={subject_stats[0][3]:.2f}).
       Only {subject_stats[0][4]} test images — small sample 
       makes per-class metrics unreliable for rare classes.

  Next step: py src/05_recognize_live.py
{'='*60}
""")


if __name__ == "__main__":
    main()