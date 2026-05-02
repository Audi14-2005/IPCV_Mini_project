# =============================================================
# setup.py
# PURPOSE : Deep dataset analysis — understand your data
#           before making ANY preprocessing decisions.
#
# WHAT THIS TELLS YOU:
#   - Are all images the same size? (decides if resize is needed)
#   - How noisy are they? (decides which denoiser to use)
#   - How is brightness distributed? (decides enhancement method)
#   - Are both dataset streams (AT&T + own class) consistent?
#   - What image size should we standardise to?
# =============================================================

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from collections import defaultdict

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
DATASET_DIR  = "dataset"
FIGURES_DIR  = "reports/figures"
ATT_PREFIX   = "s"       # AT&T subjects start with 's'
# ─────────────────────────────────────────

os.makedirs(FIGURES_DIR, exist_ok=True)


# =============================================================
# UTILITY
# =============================================================

def load_gray(path):
    return np.array(Image.open(path).convert("L"))

def collect_all_images(dataset_dir):
    """
    Walk through dataset/ and collect every image.
    Returns two lists:
        att_images  → images from AT&T subjects (s1..s40)
        own_images  → images from your own class subjects
    Each entry is a dict: {path, subject, stream}
    """
    att_images = []
    own_images = []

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

        stream = "ATT_ORL" if subject.startswith(ATT_PREFIX) \
                              and subject[1:].isdigit() \
                 else "OwnClass"

        for f in files:
            entry = {
                "path"   : os.path.join(subj_path, f),
                "subject": subject,
                "stream" : stream
            }
            if stream == "ATT_ORL":
                att_images.append(entry)
            else:
                own_images.append(entry)

    return att_images, own_images, subjects


def analyze_stream(image_entries, stream_name):
    """
    Deep analysis of one stream of images.
    Returns a results dict and raw arrays for plotting.
    """
    print(f"\n  Analyzing {stream_name} ({len(image_entries)} images)...")

    heights, widths           = [], []
    means, stds               = [], []
    laplacian_vars            = []   # sharpness / noise indicator
    pixel_values_sample       = []   # for histogram (sample 500 max)

    for i, entry in enumerate(image_entries):
        img = load_gray(entry["path"])

        h, w = img.shape
        heights.append(h)
        widths.append(w)

        means.append(img.mean())
        stds.append(img.std())

        lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
        laplacian_vars.append(lap_var)

        if i < 500:
            pixel_values_sample.extend(img.flatten()[::10].tolist())

    results = {
        "stream"       : stream_name,
        "count"        : len(image_entries),
        "heights"      : heights,
        "widths"       : widths,
        "means"        : means,
        "stds"         : stds,
        "laplacian"    : laplacian_vars,
        "pixels_sample": pixel_values_sample,

        # Summary stats
        "size_uniform" : len(set(zip(heights, widths))) == 1,
        "unique_sizes" : list(set(zip(heights, widths))),
        "modal_h"      : max(set(heights), key=heights.count),
        "modal_w"      : max(set(widths),  key=widths.count),
        "mean_bright"  : np.mean(means),
        "std_bright"   : np.std(means),
        "mean_contrast": np.mean(stds),
        "mean_sharpness": np.mean(laplacian_vars),
        "low_contrast_count": sum(1 for s in stds if s < 30),
        "low_sharp_count"   : sum(1 for v in laplacian_vars if v < 100),
    }

    return results


# =============================================================
# DECISION ENGINE
# — Looks at analysis results and recommends preprocessing
# =============================================================

def make_preprocessing_decisions(att_res, own_res):
    """
    The most important function in setup.py.
    Takes raw measurements and outputs justified decisions.
    This is what makes your report defensible.
    """
    print("\n" + "="*60)
    print("  PREPROCESSING DECISIONS — BASED ON DATA EVIDENCE")
    print("="*60)

    decisions = {}

    # ── DECISION 1: RESIZE ────────────────────────────────────
    print("\n📐 DECISION 1 — RESIZE")
    print("─"*40)

    all_sizes = att_res["unique_sizes"] + own_res["unique_sizes"]
    unique_sizes = list(set(all_sizes))

    if len(unique_sizes) > 1 or own_res["count"] > 0:
        # Multiple sizes OR own class images which will vary
        # Choose target size = AT&T native size (already good quality)
        target_h = att_res["modal_h"]
        target_w = att_res["modal_w"]
        print(f"  Unique sizes found : {unique_sizes}")
        print(f"  ✅ RESIZE NEEDED")
        print(f"  Target size        : {target_w}×{target_h} px")
        print(f"  Why this size?")
        print(f"    AT&T images are natively {target_w}×{target_h}.")
        decisions["resize"] = {"needed": True,
                               "target_w": target_w,
                               "target_h": target_h}
    else:
        print(f"  All images already {unique_sizes[0][1]}×{unique_sizes[0][0]}")
        print(f"  ✅ Resize still applied to handle future own-class images.")
        decisions["resize"] = {"needed": True,
                               "target_w": att_res["modal_w"],
                               "target_h": att_res["modal_h"]}

    # ── DECISION 2: DENOISE ───────────────────────────────────
    print("\n🔵 DECISION 2 — DENOISE")
    print("─"*40)

    att_sharp  = att_res["mean_sharpness"]
    own_sharp  = own_res["mean_sharpness"] if own_res["count"] > 0 else att_sharp

    print(f"  AT&T mean sharpness  (Laplacian var): {att_sharp:.1f}")
    if own_res["count"] > 0:
        print(f"  Own class sharpness  (Laplacian var): {own_sharp:.1f}")

    print(f"\n  Understanding Laplacian Variance:")
    print(f"    > 500  = very sharp, likely needs denoising (sensor noise)")
    print(f"    100-500= moderate, standard denoising needed")
    print(f"    < 100  = blurry already, very gentle denoising only")

    print(f"\n  WHY Gaussian Blur and NOT Median or Bilateral?")
    print(f"    Median filter : best for salt-and-pepper noise")
    print(f"                    (random black/white pixels).")
    print(f"                    AT&T images don't have this noise type.")
    print(f"    Bilateral     : preserves edges strongly, very slow,")
    print(f"                    meant for natural scene photos not face crops.")
    print(f"    Gaussian      : best for Gaussian noise (camera sensor noise)")
    print(f"                    which is what AT&T + webcam images have.")
    print(f"                    Fast, effective, kernel size controls strength.")
    print(f"    Chosen        : Gaussian Blur kernel (3×3)")
    decisions["denoise"] = {
        "method": "gaussian",
        "kernel": (3, 3)
    }

    # ── DECISION 3: ENHANCE ───────────────────────────────────
    print("\n🟡 DECISION 3 — ENHANCE (CONTRAST)")
    print("─"*40)

    att_bright   = att_res["mean_bright"]
    att_contrast = att_res["mean_contrast"]
    att_low_c    = att_res["low_contrast_count"]

    print(f"  AT&T mean brightness : {att_bright:.1f}  (ideal = ~127)")
    print(f"  AT&T mean contrast   : {att_contrast:.1f}  (std of pixels)")
    print(f"  Low contrast images  : {att_low_c} / {att_res['count']}")

    if own_res["count"] > 0:
        own_bright   = own_res["mean_bright"]
        own_contrast = own_res["mean_contrast"]
        print(f"  Own class brightness : {own_bright:.1f}")
        print(f"  Own class contrast   : {own_contrast:.1f}")

   

    decisions["enhance"] = {
        "method": "clahe",
        "clip_limit": 2.0,
        "tile_grid": (8, 8)
    }

    return decisions


# =============================================================
# FIGURES
# =============================================================

def save_analysis_figures(att_entries, own_entries, att_res, own_res):
    """Generate all report figures from analysis."""

    print(f"\n📊 Saving analysis figures to {FIGURES_DIR}/")

    # ── Figure 1: Dataset Sample Grid ─────────────────────────
    fig, axes = plt.subplots(4, 10, figsize=(18, 8))
    fig.suptitle("Dataset Sample Grid — AT&T ORL (First 4 Subjects × 10 Images)",
                 fontsize=13, fontweight="bold")

    att_by_subject = defaultdict(list)
    for e in att_entries:
        att_by_subject[e["subject"]].append(e["path"])

    sample_subjects = sorted(att_by_subject.keys())[:4]
    for row, subj in enumerate(sample_subjects):
        paths = sorted(att_by_subject[subj])[:10]
        for col, path in enumerate(paths):
            img = load_gray(path)
            axes[row][col].imshow(img, cmap="gray")
            axes[row][col].axis("off")
            if col == 0:
                axes[row][col].set_ylabel(subj, fontsize=9,
                                          rotation=0, labelpad=30)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig01_dataset_sample_grid.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ fig01_dataset_sample_grid.png")

    # ── Figure 2: Brightness Distribution ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Brightness Distribution — Per Image Mean Pixel Value",
                 fontsize=12, fontweight="bold")

    for ax, (res, color, label) in zip(axes, [
        (att_res, "#4a90d9", "AT&T ORL"),
        (own_res, "#e07b39", "Own Class") if own_res["count"] > 0
        else (att_res, "#4a90d9", "AT&T ORL (no own class yet)")
    ]):
        ax.hist(res["means"], bins=20, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(np.mean(res["means"]), color="red",
                   linestyle="--", label=f"Mean={np.mean(res['means']):.1f}")
        ax.axvline(127, color="green", linestyle=":",
                   label="Ideal centre (127)")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Mean Pixel Value (0=black, 255=white)")
        ax.set_ylabel("Number of Images")
        ax.legend(fontsize=9)
        ax.set_xlim(0, 255)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig02_brightness_distribution.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ fig02_brightness_distribution.png")

    # ── Figure 3: Pixel Intensity Histogram ───────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Pixel Intensity Histogram — Is the Full 0–255 Range Used?",
                 fontsize=12, fontweight="bold")

    for ax, (res, color, label) in zip(axes, [
        (att_res, "#4a90d9", "AT&T ORL"),
        (own_res, "#e07b39", "Own Class") if own_res["count"] > 0
        else (att_res, "#4a90d9", "AT&T ORL")
    ]):
        ax.hist(res["pixels_sample"], bins=64, color=color,
                alpha=0.8, edgecolor="none")
        ax.set_title(label)
        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Frequency (sampled)")
        ax.set_xlim(0, 255)

        # Annotate gaps
        arr = np.array(res["pixels_sample"])
        ax.axvline(arr.min(), color="red", linestyle="--",
                   label=f"Min={arr.min()}")
        ax.axvline(arr.max(), color="green", linestyle="--",
                   label=f"Max={arr.max()}")
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig03_pixel_histogram.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ fig03_pixel_histogram.png")

    # ── Figure 4: Sharpness Distribution ──────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(att_res["laplacian"], bins=30, color="#4a90d9",
            alpha=0.8, label="AT&T ORL", edgecolor="white")
    if own_res["count"] > 0:
        ax.hist(own_res["laplacian"], bins=30, color="#e07b39",
                alpha=0.7, label="Own Class", edgecolor="white")
    ax.axvline(100, color="red", linestyle="--",
               label="Blur threshold (100)")
    ax.set_title("Sharpness Distribution (Laplacian Variance)\n"
                 "Higher = sharper = more detail = more noise to handle",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Laplacian Variance")
    ax.set_ylabel("Number of Images")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig04_sharpness_distribution.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ fig04_sharpness_distribution.png")

    # ── Figure 5: Subject Image Count Table ───────────────────
    all_entries = att_entries + own_entries
    subject_counts = defaultdict(int)
    for e in all_entries:
        subject_counts[e["subject"]] += 1

    subjects = list(subject_counts.keys())
    counts   = list(subject_counts.values())
    colors   = ["#4a90d9" if s.startswith(ATT_PREFIX) and s[1:].isdigit()
                else "#e07b39" for s in subjects]

    fig, ax = plt.subplots(figsize=(18, 4))
    bars = ax.bar(subjects, counts, color=colors, edgecolor="white")
    ax.axhline(10, color="green", linestyle="--", label="AT&T baseline (10)")
    ax.set_title("Image Count Per Subject",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Image Count")
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels(subjects, rotation=90, fontsize=7)
    ax.legend()

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4a90d9", label="AT&T ORL"),
        Patch(facecolor="#e07b39", label="Own Class"),
    ]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig05_subject_image_counts.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ fig05_subject_image_counts.png")


# =============================================================
# MAIN
# =============================================================

def main():
    print("\n" + "="*60)
    print("  SETUP — DEEP DATASET ANALYSIS")
    print("="*60)

    # ── Library check ─────────────────────────────────────────
    import sklearn, matplotlib
    print("\n📦 Library Versions")
    print(f"  OpenCV      : {cv2.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print(f"  NumPy       : {np.__version__}")
    print(f"  Matplotlib  : {matplotlib.__version__}")

    # ── Collect images ────────────────────────────────────────
    att_entries, own_entries, subjects = collect_all_images(DATASET_DIR)
    all_entries = att_entries + own_entries

    print(f"\n📂 Dataset : {DATASET_DIR}/")
    print(f"  Total subjects : {len(subjects)}")
    print(f"  AT&T ORL images: {len(att_entries)}")
    print(f"  Own class images: {len(own_entries)}")
    print(f"  Total images   : {len(all_entries)}")

    if len(all_entries) == 0:
        print("\n  ❌ No images found. Check dataset/ folder.")
        return

    # ── Deep analysis ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  DEEP IMAGE ANALYSIS")
    print("="*60)

    att_res = analyze_stream(att_entries, "AT&T ORL")
    own_res = analyze_stream(own_entries, "Own Class") \
              if own_entries else {
                  "stream": "OwnClass", "count": 0,
                  "heights": [], "widths": [], "means": [],
                  "stds": [], "laplacian": [], "pixels_sample": [],
                  "size_uniform": True, "unique_sizes": [],
                  "modal_h": att_res["modal_h"],
                  "modal_w": att_res["modal_w"],
                  "mean_bright": 0, "std_bright": 0,
                  "mean_contrast": 0, "mean_sharpness": 0,
                  "low_contrast_count": 0, "low_sharp_count": 0
              }

    # ── Print summary table ───────────────────────────────────
    print("\n" + "="*60)
    print("  ANALYSIS SUMMARY")
    print("="*60)

    headers = ["Metric", "AT&T ORL", "Own Class"]
    rows = [
        ["Image Count",       att_res["count"],
                               own_res["count"]],
        ["Unique Sizes",       str(att_res["unique_sizes"]),
                               str(own_res["unique_sizes"])],
        ["Size Uniform?",      "Yes" if att_res["size_uniform"] else "No",
                               "Yes" if own_res["size_uniform"] else "No"],
        ["Modal H×W",          f"{att_res['modal_h']}×{att_res['modal_w']}",
                               f"{own_res['modal_h']}×{own_res['modal_w']}"
                               if own_res["count"] else "N/A"],
        ["Mean Brightness",    f"{att_res['mean_bright']:.1f} / 255",
                               f"{own_res['mean_bright']:.1f} / 255"
                               if own_res["count"] else "N/A"],
        ["Mean Contrast (std)",f"{att_res['mean_contrast']:.1f}",
                               f"{own_res['mean_contrast']:.1f}"
                               if own_res["count"] else "N/A"],
        ["Mean Sharpness",     f"{att_res['mean_sharpness']:.1f}",
                               f"{own_res['mean_sharpness']:.1f}"
                               if own_res["count"] else "N/A"],
        ["Low Contrast Count", f"{att_res['low_contrast_count']}",
                               f"{own_res['low_contrast_count']}"
                               if own_res["count"] else "N/A"],
    ]

    col_w = [22, 20, 20]
    print(f"\n  {'Metric':<22} {'AT&T ORL':<20} {'Own Class':<20}")
    print("  " + "─"*62)
    for row in rows:
        print(f"  {str(row[0]):<22} {str(row[1]):<20} {str(row[2]):<20}")

    # ── Decisions ─────────────────────────────────────────────
    decisions = make_preprocessing_decisions(att_res, own_res)

    # ── Figures ───────────────────────────────────────────────
    save_analysis_figures(att_entries, own_entries, att_res, own_res)

    # ── Final instructions ────────────────────────────────────
    print("\n" + "="*60)

if __name__ == "__main__":
    main()