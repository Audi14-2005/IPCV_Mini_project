# =============================================================
# 02_train.py
# PURPOSE : Load preprocessed train set → fit PCA → train SVM
#           → save models → generate report figures
#
# PIPELINE:
#   1. Load all images from dataset_processed/train/
#   2. Flatten each 92×112 image → 10304-dim vector
#   3. Fit PCA on train ONLY  ← CRITICAL: never on test data
#   4. n_components = 95% variance (elbow method)
#   5. Project train faces to PCA space (eigenface embeddings)
#   6. Train SVM (RBF kernel) with GridSearchCV 5-fold CV
#   7. Save:
#       pca_model.pkl       ← PCA (fit on train)
#       svm_model.pkl       ← Tuned SVM pipeline
#       label_encoder.pkl   ← Subject names ↔ integers
#       class_names.pkl     ← Ordered list of class names
#       train_meta.pkl      ← Metadata for evaluate script
#
# CRITICAL FIX vs original:
#   Both pca_model, svm_model, label_encoder AND class_names
#   are saved as pickle files.  The original 05_recognize_live.py
#   tried to load "class_names.pkl" which never existed — this
#   caused a FileNotFoundError on every live recognition attempt.
#   Now it is explicitly created here.
#
# RUN:
#   py src/02_train.py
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

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────────────────────
PROCESSED_DIR  = "dataset_processed"
TRAIN_DIR      = os.path.join(PROCESSED_DIR, "train")
MODELS_DIR     = "models"
FIGURES_DIR    = "reports/figures"

VARIANCE_THRESHOLD = 0.95
RANDOM_SEED        = 42

SVM_PARAM_GRID = {
    "svm__C":     [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.001, 0.0001],
}
CV_FOLDS = 5
# ─────────────────────────────────────────────────────────────

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_train_data(train_dir):
    """
    Walk train_dir/subject_name/*.png → load all.
    Returns X (n, N_PIXELS) float32, labels, subjects list.
    """
    X, labels = [], []
    subjects = sorted([d for d in os.listdir(train_dir)
                       if os.path.isdir(os.path.join(train_dir, d))])
    for subj in subjects:
        subj_dir = os.path.join(train_dir, subj)
        for fname in sorted(os.listdir(subj_dir)):
            if not fname.lower().endswith(('.png', '.pgm', '.jpg')):
                continue
            img = np.array(
                Image.open(os.path.join(subj_dir, fname)).convert("L"),
                dtype=np.float32)
            X.append(img.flatten())
            labels.append(subj)
    return np.array(X), labels, subjects


def find_n_components(pca_full, threshold=VARIANCE_THRESHOLD):
    """
    Minimum components explaining ≥ threshold of total variance.

    WHY 95% and not 99%:
        PCA's job is dimensionality reduction — compress the
        SIGNAL and discard NOISE.  Noise is spread across all
        components but concentrated in the lower-variance ones.
        At 99%, the tail components captured are mostly noise
        embedded in residual variance.  The SVM then trains on
        noise dimensions, reducing generalisation.

        95% is the standard academic threshold: it retains the
        information that varies consistently across people
        (identity, illumination direction, expression) while
        dropping random-sensor-noise dimensions.

        Empirically for AT&T: ~95% variance is reached at
        ~100-140 components (from 10304), giving a 73-100×
        compression.  The SVM trains much faster on 130 numbers
        than on 10304, and generalises better.
    """
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n = int(np.searchsorted(cumvar, threshold)) + 1
    return n


# ─────────────────────────────────────────────────────────────
# REPORT FIGURES
# ─────────────────────────────────────────────────────────────

def save_eigenfaces_figure(pca, n_components):
    """Top-20 eigenfaces + mean face."""
    n_show = min(20, n_components)
    n_cols = 5
    n_rows = (n_show + 1) // n_cols + 1

    fig = plt.figure(figsize=(14, 3.2 * n_rows))
    fig.suptitle(f"Eigenfaces — Top {n_show} Principal Components + Mean Face",
                 fontsize=12, fontweight="bold")

    ax = fig.add_subplot(n_rows, n_cols, 1)
    ax.imshow(pca.mean_.reshape(TARGET_H, TARGET_W), cmap="gray")
    ax.set_title("Mean Face", fontsize=8, fontweight="bold")
    ax.axis("off")

    for i in range(n_show):
        ax = fig.add_subplot(n_rows, n_cols, i + 2)
        ef = pca.components_[i].reshape(TARGET_H, TARGET_W)
        ef_disp = (ef - ef.min()) / (ef.max() - ef.min() + 1e-8)
        ax.imshow(ef_disp, cmap="gray")
        var_pct = pca.explained_variance_ratio_[i] * 100
        ax.set_title(f"EF {i+1}\n{var_pct:.1f}%", fontsize=7)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig10_eigenfaces.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig10_eigenfaces.png")


def save_variance_curve(pca_full, n_components):
    """Cumulative variance vs components — elbow figure."""
    cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100
    comps  = np.arange(1, len(cumvar) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PCA — Cumulative Explained Variance (Elbow Method)",
                 fontsize=12, fontweight="bold")

    for ax, (end, title) in zip(axes, [
        (len(cumvar), "Full Range"),
        (min(n_components * 3, len(cumvar)), "Zoomed — Elbow Region")
    ]):
        ax.plot(comps[:end], cumvar[:end], color="#4a90d9", linewidth=2)
        ax.axhline(95, color="red",   linestyle="--", linewidth=1.5,
                   label="95% threshold")
        ax.axvline(n_components, color="green", linestyle="--", linewidth=1.5,
                   label=f"n={n_components}")
        ax.scatter([n_components], [cumvar[n_components-1]],
                   color="green", s=80, zorder=5)
        ax.set_xlabel("Number of Components"); ax.set_ylabel("Cum. Variance (%)")
        ax.set_title(title); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 101)

    textstr = (f"Chosen: {n_components} components\n"
               f"Variance: {cumvar[n_components-1]:.1f}%\n"
               f"Input: {N_PIXELS:,} dims\n"
               f"Compression: {N_PIXELS//n_components}×")
    axes[1].text(0.97, 0.05, textstr, transform=axes[1].transAxes,
                 fontsize=8, va="bottom", ha="right",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig11_variance_curve.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig11_variance_curve.png")


def save_pca_projection(X_pca, labels, subjects):
    """PCA scatter — PC1 vs PC2, coloured by subject."""
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle("PCA Space — PC1 vs PC2 (clusters = same person)",
                 fontsize=11, fontweight="bold")
    cmap = plt.cm.get_cmap("tab20", min(len(subjects), 41))
    subj_to_idx = {s: i for i, s in enumerate(subjects)}
    label_arr = np.array(labels)
    for subj in subjects:
        mask = label_arr == subj
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   color=cmap(subj_to_idx[subj]), alpha=0.7, s=25, label=subj)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.set_title(f"{len(subjects)} subjects, {len(labels)} images", fontsize=9)
    if len(subjects) <= 20:
        ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.2); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig12_pca_projection.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig12_pca_projection.png")


def save_reconstruction_figure(pca, X_train, n_components):
    """Original vs reconstruction at 10, 50, n_components."""
    test_ks = [10, 50, n_components]
    n_rows  = 3; n_cols = 1 + len(test_ks)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3 * n_cols, 3.2 * n_rows))
    fig.suptitle("PCA Reconstruction — More Components = Better Identity Preservation",
                 fontsize=11, fontweight="bold")

    for col, title in enumerate(["Original"] + [f"{k} components" for k in test_ks]):
        axes[0][col].set_title(title, fontsize=9, fontweight="bold")

    for row in range(n_rows):
        idx = row * (len(X_train) // n_rows)
        orig = X_train[idx]
        axes[row][0].imshow(orig.reshape(TARGET_H, TARGET_W),
                            cmap="gray", vmin=0, vmax=255)
        axes[row][0].axis("off")
        for col, k in enumerate(test_ks, 1):
            comps_k = pca.components_[:k]
            proj    = (orig - pca.mean_) @ comps_k.T
            recon   = np.clip(proj @ comps_k + pca.mean_, 0, 255)
            axes[row][col].imshow(recon.reshape(TARGET_H, TARGET_W),
                                  cmap="gray", vmin=0, vmax=255)
            axes[row][col].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig13_reconstruction.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig13_reconstruction.png")


def save_gridsearch_heatmap(grid_search):
    """GridSearchCV accuracy heatmap (C vs gamma)."""
    results  = grid_search.cv_results_
    C_vals   = SVM_PARAM_GRID["svm__C"]
    g_vals   = SVM_PARAM_GRID["svm__gamma"]
    scores   = np.zeros((len(C_vals), len(g_vals)))

    for i, C in enumerate(C_vals):
        for j, g in enumerate(g_vals):
            mask = ((results["param_svm__C"] == C) &
                    (results["param_svm__gamma"] == g))
            if mask.any():
                scores[i, j] = results["mean_test_score"][mask][0]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("GridSearchCV — CV Accuracy (C vs gamma, RBF kernel, 5-fold)",
                 fontsize=11, fontweight="bold")
    im = ax.imshow(scores, cmap="YlGn", aspect="auto",
                   vmin=scores.min()-0.01, vmax=scores.max()+0.01)
    plt.colorbar(im, ax=ax, label="Mean CV Accuracy")
    ax.set_xticks(range(len(g_vals))); ax.set_xticklabels([str(g) for g in g_vals], fontsize=9)
    ax.set_yticks(range(len(C_vals))); ax.set_yticklabels([str(C) for C in C_vals], fontsize=9)
    ax.set_xlabel("gamma"); ax.set_ylabel("C")
    for i in range(len(C_vals)):
        for j in range(len(g_vals)):
            ax.text(j, i, f"{scores[i,j]:.3f}", ha="center", va="center", fontsize=8,
                    color="black" if scores[i,j] > scores.mean() else "gray")
    bi, bj = np.unravel_index(scores.argmax(), scores.shape)
    ax.add_patch(plt.Rectangle((bj-0.5, bi-0.5), 1, 1, fill=False,
                                edgecolor="red", linewidth=3,
                                label=f"Best C={C_vals[bi]} γ={g_vals[bj]}"))
    ax.legend(fontsize=9); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig14_gridsearch_heatmap.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig14_gridsearch_heatmap.png")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  PHASE 3 — PCA EIGENFACE + SVM TRAINING")
    print("=" * 60)

    print(f"\n📂 Loading train data from {TRAIN_DIR}/...")
    X_train_raw, labels_train, subjects = load_train_data(TRAIN_DIR)

    print(f"   Subjects        : {len(subjects)}")
    print(f"   Train images    : {len(X_train_raw)}")
    print(f"   Image vector    : {N_PIXELS} dims ({TARGET_W}×{TARGET_H})")

    le      = LabelEncoder()
    y_train = le.fit_transform(labels_train)

    # ── PCA ───────────────────────────────────────────────────
    print(f"\n🔬 Fitting PCA on train only...")
    n_max    = min(len(X_train_raw), N_PIXELS) - 1
    pca_full = PCA(n_components=n_max, random_state=RANDOM_SEED,
                   svd_solver="randomized", whiten=True)
    pca_full.fit(X_train_raw)

    n_components = find_n_components(pca_full, VARIANCE_THRESHOLD)
    cumvar_at_n  = (np.cumsum(pca_full.explained_variance_ratio_)
                    [n_components - 1] * 100)

    print(f"   n_components for 95% variance: {n_components}")
    print(f"   Actual variance at n          : {cumvar_at_n:.2f}%")
    print(f"   Compression                   : {N_PIXELS // n_components}× "
          f"({N_PIXELS} → {n_components} dims)")

    pca = PCA(n_components=n_components, random_state=RANDOM_SEED,
              svd_solver="randomized", whiten=True)
    X_train_pca = pca.fit_transform(X_train_raw)
    print(f"   Train PCA matrix: {X_train_pca.shape}")

    # ── SVM ───────────────────────────────────────────────────
    print(f"\n🤖 GridSearchCV SVM (RBF, {CV_FOLDS}-fold)...")
    pipeline = Pipeline([
        ("svm", SVC(kernel="rbf", probability=True,
                    random_state=RANDOM_SEED, class_weight="balanced"))
    ])
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(pipeline, SVM_PARAM_GRID, cv=cv,
                               scoring="accuracy", n_jobs=-1, verbose=1, refit=True)
    grid_search.fit(X_train_pca, y_train)

    best_C     = grid_search.best_params_["svm__C"]
    best_gamma = grid_search.best_params_["svm__gamma"]
    best_cv    = grid_search.best_score_ * 100
    svm_best   = grid_search.best_estimator_
    train_acc  = svm_best.score(X_train_pca, y_train) * 100

    print(f"   Best C        : {best_C}")
    print(f"   Best gamma    : {best_gamma}")
    print(f"   CV accuracy   : {best_cv:.2f}%")
    print(f"   Train accuracy: {train_acc:.2f}%")

    # ── Save models ───────────────────────────────────────────
    # CRITICAL: ALL saves use pickle (not joblib).
    # 05_recognize_live.py must use pickle.load() to match.
    # class_names.pkl is saved explicitly — this was MISSING in
    # the original code, causing FileNotFoundError in live recog.
    print(f"\n💾 Saving models to {MODELS_DIR}/...")

    model_files = {
        "pca_model.pkl":     pca,
        "svm_model.pkl":     svm_best,
        "label_encoder.pkl": le,
        "class_names.pkl":   list(le.classes_),   # ← was missing
        "train_meta.pkl": {
            "n_components": n_components,
            "cumvar_pct":   cumvar_at_n,
            "n_train":      len(X_train_raw),
            "n_subjects":   len(subjects),
            "subjects":     subjects,
            "best_C":       best_C,
            "best_gamma":   best_gamma,
            "best_cv_acc":  best_cv,
            "train_acc":    train_acc,
        }
    }
    for fname, obj in model_files.items():
        with open(os.path.join(MODELS_DIR, fname), "wb") as f:
            pickle.dump(obj, f)
        print(f"   ✅ {fname}")

    # ── Figures ───────────────────────────────────────────────
    print(f"\n📊 Generating figures...")
    save_eigenfaces_figure(pca, n_components)
    save_variance_curve(pca_full, n_components)
    save_pca_projection(X_train_pca, labels_train, subjects)
    save_reconstruction_figure(pca, X_train_raw, n_components)
    save_gridsearch_heatmap(grid_search)

    print(f"""
{'='*60}
  TRAINING COMPLETE
{'='*60}
  PCA:  {n_components} components  |  {cumvar_at_n:.1f}% variance
        {N_PIXELS // n_components}× compression
  SVM:  C={best_C}  gamma={best_gamma}
        CV accuracy : {best_cv:.2f}%
        Train acc   : {train_acc:.2f}%

  Models → {MODELS_DIR}/
    pca_model.pkl     PCA transformer
    svm_model.pkl     Tuned SVM (Pipeline)
    label_encoder.pkl Subject name ↔ integer
    class_names.pkl   Ordered class name list  ← was missing
    train_meta.pkl    Metadata

  Figures → {FIGURES_DIR}/
    fig10 Eigenfaces + mean face
    fig11 Cumulative variance / elbow
    fig12 PCA scatter (PC1 vs PC2)
    fig13 Reconstruction at 10/50/{n_components} components
    fig14 GridSearch heatmap

  Next step: py src/03_evaluate.py
{'='*60}
""")


if __name__ == "__main__":
    main()
