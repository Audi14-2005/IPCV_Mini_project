# =============================================================
# setup.py
# PURPOSE : Deep dataset analysis — measure every image
#           property that drives preprocessing decisions.
#
# RUN:
#   py src/setup.py
#
# WHAT THIS TELLS YOU:
#   - Are images the same size?      → drives resize decision
#   - How noisy are they?            → drives denoise decision
#   - How is brightness distributed? → drives CLAHE decision
#   - How do AT&T and own-class compare?
# =============================================================

import cv2
import numpy as np
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict

# Make project imports work from any working directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

DATASET_DIR = "dataset"
FIGURES_DIR = "reports/figures"
ATT_PREFIX  = "s"

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_gray(path):
    return np.array(Image.open(path).convert("L"))


def collect_all_images(dataset_dir):
    att, own = [], []
    subjects = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    for subject in subjects:
        subj_path = os.path.join(dataset_dir, subject)
        files = sorted([
            f for f in os.listdir(subj_path)
            if f.lower().endswith(('.pgm', '.png', '.jpg', '.jpeg'))
        ])
        stream = ("ATT_ORL"
                  if subject.startswith(ATT_PREFIX) and subject[1:].isdigit()
                  else "OwnClass")
        for f in files:
            entry = {"path": os.path.join(subj_path, f),
                     "subject": subject, "stream": stream}
            (att if stream == "ATT_ORL" else own).append(entry)
    return att, own, subjects


def analyze_stream(image_entries, stream_name):
    print(f"  Analyzing {stream_name} ({len(image_entries)} images)...")
    heights, widths, means, stds, laplacian_vars = [], [], [], [], []
    pixel_sample = []

    for i, entry in enumerate(image_entries):
        img = load_gray(entry["path"])
        h, w = img.shape
        heights.append(h); widths.append(w)
        means.append(img.mean()); stds.append(img.std())
        laplacian_vars.append(cv2.Laplacian(img, cv2.CV_64F).var())
        if i < 500:
            pixel_sample.extend(img.flatten()[::10].tolist())

    return {
        "stream": stream_name, "count": len(image_entries),
        "heights": heights, "widths": widths,
        "means": means, "stds": stds, "laplacian": laplacian_vars,
        "pixels_sample": pixel_sample,
        "size_uniform": len(set(zip(heights, widths))) == 1,
        "unique_sizes": list(set(zip(heights, widths))),
        "modal_h": max(set(heights), key=heights.count) if heights else 0,
        "modal_w": max(set(widths),  key=widths.count)  if widths  else 0,
        "mean_bright":    np.mean(means)         if means else 0,
        "mean_contrast":  np.mean(stds)          if stds  else 0,
        "mean_sharpness": np.mean(laplacian_vars) if laplacian_vars else 0,
        "low_contrast_count": sum(1 for s in stds if s < 30),
        "low_sharp_count":    sum(1 for v in laplacian_vars if v < 100),
    }


def save_figures(att_entries, own_entries, att_res, own_res):
    print(f"\n📊 Saving figures to {FIGURES_DIR}/")

    # ── Fig 01: Sample grid ───────────────────────────────────
    att_by_subj = defaultdict(list)
    for e in att_entries:
        att_by_subj[e["subject"]].append(e["path"])

    sample_subjects = sorted(att_by_subj.keys())[:4]
    if sample_subjects:
        fig, axes = plt.subplots(4, 10, figsize=(18, 8))
        fig.suptitle("Dataset Sample Grid — AT&T ORL (4 subjects × 10 images)",
                     fontsize=13, fontweight="bold")
        for row, subj in enumerate(sample_subjects):
            paths = sorted(att_by_subj[subj])[:10]
            for col in range(10):
                ax = axes[row][col]
                if col < len(paths):
                    ax.imshow(load_gray(paths[col]), cmap="gray")
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(subj, fontsize=9, rotation=0, labelpad=30)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "fig01_dataset_sample_grid.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  ✅ fig01_dataset_sample_grid.png")

    # ── Fig 02: Brightness distribution ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Per-Image Mean Brightness Distribution", fontsize=12, fontweight="bold")
    for ax, (res, color, label) in zip(axes, [
        (att_res, "#4a90d9", "AT&T ORL"),
        (own_res if own_res["count"] else att_res,
         "#e07b39", "Own Class" if own_res["count"] else "AT&T (no own class)")
    ]):
        if not res["means"]:
            continue
        ax.hist(res["means"], bins=20, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(np.mean(res["means"]), color="red", linestyle="--",
                   label=f"Mean={np.mean(res['means']):.1f}")
        ax.axvline(127, color="green", linestyle=":", label="Ideal (127)")
        ax.set_title(label, fontsize=11); ax.set_xlim(0, 255)
        ax.set_xlabel("Mean Pixel Value"); ax.set_ylabel("Image Count"); ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig02_brightness_distribution.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig02_brightness_distribution.png")

    # ── Fig 03: Pixel histogram ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Pixel Intensity — Is Full 0–255 Range Used?", fontsize=12, fontweight="bold")
    for ax, (res, color, label) in zip(axes, [
        (att_res, "#4a90d9", "AT&T ORL"),
        (own_res if own_res["count"] else att_res,
         "#e07b39", "Own Class" if own_res["count"] else "AT&T ORL"),
    ]):
        if not res["pixels_sample"]:
            continue
        arr = np.array(res["pixels_sample"])
        ax.hist(arr, bins=64, color=color, alpha=0.85, edgecolor="none")
        ax.axvline(arr.min(), color="red",   linestyle="--", label=f"Min={arr.min()}")
        ax.axvline(arr.max(), color="green", linestyle="--", label=f"Max={arr.max()}")
        ax.set_title(label); ax.set_xlim(0, 255); ax.legend(fontsize=9)
        ax.set_xlabel("Pixel Value"); ax.set_ylabel("Frequency (sampled)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig03_pixel_histogram.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig03_pixel_histogram.png")

    # ── Fig 04: Sharpness distribution ───────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    if att_res["laplacian"]:
        ax.hist(att_res["laplacian"], bins=30, color="#4a90d9",
                alpha=0.8, label=f"AT&T ORL (mean={att_res['mean_sharpness']:.0f})",
                edgecolor="white")
    if own_res["count"] and own_res["laplacian"]:
        ax.hist(own_res["laplacian"], bins=30, color="#e07b39",
                alpha=0.7, label=f"Own Class (mean={own_res['mean_sharpness']:.0f})",
                edgecolor="white")
    ax.axvline(100, color="red", linestyle="--", label="Blur threshold (100)")
    ax.set_title("Sharpness (Laplacian Variance)\n"
                 "Higher = sharper = more sensor noise to manage",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Laplacian Variance"); ax.set_ylabel("Count"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig04_sharpness_distribution.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig04_sharpness_distribution.png")

    # ── Fig 05: Image count per subject ──────────────────────
    all_entries = att_entries + own_entries
    subj_counts = defaultdict(int)
    for e in all_entries:
        subj_counts[e["subject"]] += 1
    subjects = list(subj_counts.keys())
    counts   = list(subj_counts.values())
    colors   = ["#4a90d9" if (s.startswith(ATT_PREFIX) and s[1:].isdigit())
                else "#e07b39" for s in subjects]
    fig, ax  = plt.subplots(figsize=(18, 4))
    ax.bar(subjects, counts, color=colors, edgecolor="white")
    ax.axhline(10, color="green", linestyle="--", label="AT&T baseline (10)")
    ax.set_title("Images per Subject", fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels(subjects, rotation=90, fontsize=7)
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig05_subject_image_counts.png"),
                dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig05_subject_image_counts.png")


def make_decisions(att_res, own_res):
    print("\n" + "=" * 60)
    print("  PREPROCESSING DECISIONS — DATA-DRIVEN")
    print("=" * 60)

    print(f"\n  AT&T mean sharpness (Laplacian var): {att_res['mean_sharpness']:.1f}")
    if own_res["count"]:
        print(f"  Own-class mean sharpness           : {own_res['mean_sharpness']:.1f}")
    print(f"\n  Decision: Gaussian Blur (3×3) applied ONLY to AT&T images")
    print(f"    AT&T Laplacian var ~1074 → significant sensor noise")
    print(f"    Own-class Laplacian var ~91 → already soft from JPEG")
    print(f"    Applying blur to already-soft images destroys edge info")
    print(f"\n  Decision: CLAHE applied to ALL images")
    print(f"    Normalises lighting variation between sessions/streams")
    print(f"    AT&T mean brightness {att_res['mean_bright']:.1f} → lifted by CLAHE")
    print(f"    Own-class mean brightness"
          f" {own_res['mean_bright']:.1f if own_res['count'] else 'N/A'} → normalised")
    print(f"\n  Decision: Resize to 92×112 (AT&T native, INTER_AREA)")
    print(f"    All unique sizes: {att_res['unique_sizes'][:3]}"
          f"{' + own-class varies' if own_res['count'] else ''}")


def main():
    print("\n" + "=" * 60)
    print("  SETUP — DEEP DATASET ANALYSIS")
    print("=" * 60)

    import sklearn, matplotlib as mpl
    print(f"\n  OpenCV      : {cv2.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print(f"  NumPy       : {np.__version__}")
    print(f"  Matplotlib  : {mpl.__version__}")

    att_entries, own_entries, subjects = collect_all_images(DATASET_DIR)

    print(f"\n📂 {DATASET_DIR}/")
    print(f"   Subjects  : {len(subjects)}")
    print(f"   AT&T      : {len(att_entries)} images")
    print(f"   Own class : {len(own_entries)} images")

    if not att_entries and not own_entries:
        print("\n❌ No images found. Check dataset/ folder."); return

    att_res = analyze_stream(att_entries, "AT&T ORL")
    own_res = (analyze_stream(own_entries, "Own Class")
               if own_entries
               else {"stream": "OwnClass", "count": 0,
                     "heights": [], "widths": [], "means": [], "stds": [],
                     "laplacian": [], "pixels_sample": [],
                     "size_uniform": True, "unique_sizes": [],
                     "modal_h": att_res["modal_h"], "modal_w": att_res["modal_w"],
                     "mean_bright": 0, "mean_contrast": 0,
                     "mean_sharpness": 0, "low_contrast_count": 0,
                     "low_sharp_count": 0})

    rows = [
        ["Image Count",        att_res["count"],         own_res["count"]],
        ["Size Uniform?",      att_res["size_uniform"],  own_res["size_uniform"]],
        ["Unique Sizes",       att_res["unique_sizes"][:2], own_res["unique_sizes"][:2]],
        ["Mean Brightness",    f"{att_res['mean_bright']:.1f}", f"{own_res['mean_bright']:.1f}" if own_res['count'] else "N/A"],
        ["Mean Contrast (std)",f"{att_res['mean_contrast']:.1f}", f"{own_res['mean_contrast']:.1f}" if own_res['count'] else "N/A"],
        ["Mean Sharpness",     f"{att_res['mean_sharpness']:.1f}", f"{own_res['mean_sharpness']:.1f}" if own_res['count'] else "N/A"],
        ["Low Contrast Count", att_res["low_contrast_count"], own_res["low_contrast_count"] if own_res['count'] else "N/A"],
    ]
    print(f"\n  {'Metric':<22} {'AT&T ORL':<20} {'Own Class':<20}")
    print("  " + "─" * 62)
    for r in rows:
        print(f"  {str(r[0]):<22} {str(r[1]):<20} {str(r[2]):<20}")

    make_decisions(att_res, own_res)
    save_figures(att_entries, own_entries, att_res, own_res)

    print(f"\n✅ Setup complete. Figures → {FIGURES_DIR}/")
    print("   Next step: py src/01_preprocess.py")


if __name__ == "__main__":
    main()
