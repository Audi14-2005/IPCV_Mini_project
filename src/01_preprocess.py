# =============================================================
# 01_preprocess.py
# PURPOSE : Load raw images → shared preprocessing → 80/20 split
#           → save to dataset_processed/train/ and test/
#
# PIPELINE PER IMAGE (via utils/preprocess.py):
#   1. Load as grayscale
#   2. Detect & crop face  (Haar Cascade)
#   3. Pad to 92:112 aspect ratio   ← prevents face squish
#   4. Resize to 92×112             ← INTER_AREA, no aliasing
#   5. Gaussian denoise             ← AT&T only (Laplacian ~1074)
#   6. CLAHE contrast enhancement   ← both streams
#   7. 80/20 split → save PNG
#
# CRITICAL:
#   utils/preprocess.py is the single source of truth.
#   05_recognize_live.py imports the SAME function so the
#   live frame gets pixel-identical processing to training data.
#
# RUN:
#   py src/01_preprocess.py
# =============================================================

import cv2
import numpy as np
import os
import sys
import shutil
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils.preprocess import (
    preprocess_face_roi, detect_face, sharpness,
    TARGET_W, TARGET_H
)

# ─────────────────────────────────────────────────────────────
RAW_DIR     = "dataset"
OUT_DIR     = "dataset_processed"
FIGURES_DIR = "reports/figures"
TRAIN_RATIO = 0.80
RANDOM_SEED = 42
ATT_PREFIX  = "s"
# AT&T Laplacian var ~1074, own-class ~91. Threshold to decide denoise:
SHARP_DENOISE_THRESHOLD = 200   # images ABOVE this get Gaussian blur
# ─────────────────────────────────────────────────────────────

random.seed(RANDOM_SEED)
os.makedirs(FIGURES_DIR, exist_ok=True)


def is_att(subject_name):
    return subject_name.startswith(ATT_PREFIX) and subject_name[1:].isdigit()


def load_gray(path):
    return np.array(Image.open(path).convert("L"))


def detect_and_crop(img):
    """
    Try to detect face; fall back to full image.

    WHY fallback to full image for AT&T:
        AT&T images ARE tightly cropped face photos already.
        The Haar detector sometimes misses them because there
        is no background context for the cascade to anchor on.
        Returning the full image is safe — it IS the face.
        The fallback is logged so you can track how often it
        fires.  High fallback rate means the detector needs
        tuning or the images are abnormal.
    """
    face = detect_face(img, min_size=(40, 40))
    if face is None:
        return img, False   # full image fallback
    x, y, w, h = face
    return img[y:y+h, x:x+w], True


def preprocess_one(img, subject_name):
    """
    Full preprocessing pipeline for one image.
    Returns processed image + step dict for report figures.

    The `apply_denoise` flag is True only for AT&T images
    because their Laplacian variance (~1074) indicates genuine
    sensor noise that Gaussian blur can suppress.
    Own-class webcam images have Laplacian variance ~91 —
    they are already soft from JPEG compression in the webcam
    driver; any additional blur would destroy usable edge info.
    """
    att = is_att(subject_name)

    cropped, detected = detect_and_crop(img)
    steps = {"raw": img, "cropped": cropped}

    # Measure sharpness of the crop to decide denoise
    lap_var = sharpness(cropped)
    apply_denoise = att and (lap_var > SHARP_DENOISE_THRESHOLD)

    processed = preprocess_face_roi(cropped, apply_denoise=apply_denoise)
    steps["processed"] = processed

    return processed, steps, detected


# ─────────────────────────────────────────────────────────────
# REPORT FIGURES
# ─────────────────────────────────────────────────────────────

def save_pipeline_figure(att_entries, own_entries):
    """
    Before → After for one AT&T subject and one own-class subject.
    Shows raw image vs final preprocessed result clearly side-by-side.
    """
    streams = []
    if att_entries:  streams.append(("AT&T ORL",        att_entries[0]))
    if own_entries:  streams.append(("Own Class (Webcam)", own_entries[0]))
    if not streams:  return

    n_rows = len(streams)
    fig, axes = plt.subplots(n_rows, 2, figsize=(8, 4 * n_rows))
    if n_rows == 1:
        axes = [axes]
    fig.suptitle("Preprocessing: Raw vs Processed (Resize + Denoise + CLAHE)",
                 fontsize=12, fontweight="bold")

    for row, (stream_name, entry) in enumerate(streams):
        img = load_gray(entry["path"])
        _, steps, _ = preprocess_one(img, entry["subject"])

        axes[row][0].imshow(steps["raw"],       cmap="gray", vmin=0, vmax=255)
        axes[row][0].set_title("Raw Image",     fontsize=9, fontweight="bold")
        axes[row][0].axis("off")

        axes[row][1].imshow(steps["processed"], cmap="gray", vmin=0, vmax=255)
        axes[row][1].set_title(f"Processed (92×112, CLAHE)\n{stream_name}",
                               fontsize=9, fontweight="bold")
        axes[row][1].axis("off")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig06_preprocessing_pipeline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig06_preprocessing_pipeline.png")


def save_multi_subject_pipeline(att_entries):
    """
    5 AT&T subjects × Raw + Processed.
    Proves pipeline consistency across different faces.
    """
    att_by_subj = defaultdict(list)
    for e in att_entries:
        att_by_subj[e["subject"]].append(e)

    sample = [s for s in ["s1","s10","s20","s30","s40"] if s in att_by_subj]
    if not sample: return

    fig, axes = plt.subplots(len(sample), 2, figsize=(7, 3.5 * len(sample)))
    fig.suptitle("Pipeline Consistency — 5 Subjects × Raw vs Processed",
                 fontsize=12, fontweight="bold")

    for row, subj in enumerate(sample):
        entry = att_by_subj[subj][0]
        img   = load_gray(entry["path"])
        _, steps, _ = preprocess_one(img, subj)
        axes[row][0].imshow(steps["raw"],       cmap="gray", vmin=0, vmax=255)
        axes[row][0].axis("off")
        axes[row][1].imshow(steps["processed"], cmap="gray", vmin=0, vmax=255)
        axes[row][1].axis("off")
        if row == 0:
            axes[row][0].set_title("Raw",       fontsize=9, fontweight="bold")
            axes[row][1].set_title("Processed", fontsize=9, fontweight="bold")
        axes[row][0].set_ylabel(subj, fontsize=9, rotation=0, labelpad=28, va="center")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig07_multi_subject_pipeline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig07_multi_subject_pipeline.png")


def save_histogram_comparison(att_entries, own_entries):
    """
    Pixel intensity histogram Before vs After.
    After CLAHE, the histogram should span the full 0-255 range —
    proof that contrast enhancement worked.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    fig.suptitle("Pixel Intensity — Before vs After Preprocessing",
                 fontsize=12, fontweight="bold")

    for col, (entries, stream_label) in enumerate([
        (att_entries[:50], "AT&T ORL"),
        (own_entries[:10], "Own Class")
    ]):
        if not entries:
            axes[0][col].set_visible(False)
            axes[1][col].set_visible(False)
            continue

        raw_px, proc_px = [], []
        for e in entries:
            raw = load_gray(e["path"])
            raw_px.extend(raw.flatten()[::5].tolist())
            proc, _, _ = preprocess_one(raw, e["subject"])
            proc_px.extend(proc.flatten()[::5].tolist())

        raw_arr  = np.array(raw_px)
        proc_arr = np.array(proc_px)

        for row_idx, (arr, title) in enumerate([
            (raw_arr,  f"{stream_label} — BEFORE"),
            (proc_arr, f"{stream_label} — AFTER"),
        ]):
            ax = axes[row_idx][col]
            color = "#5b9bd5" if row_idx == 0 else "#70ad47"
            ax.hist(arr, bins=64, color=color, alpha=0.85, edgecolor="none")
            ax.set_title(title, fontsize=10)
            ax.set_xlim(0, 255)
            ax.axvline(arr.min(), color="red",   linestyle="--", linewidth=1.2,
                       label=f"min={int(arr.min())}")
            ax.axvline(arr.max(), color="green", linestyle="--", linewidth=1.2,
                       label=f"max={int(arr.max())}")
            ax.legend(fontsize=8)
            ax.set_xlabel("Pixel Value"); ax.set_ylabel("Frequency")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig08_histogram_before_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig08_histogram_before_after.png")


def save_sharpness_figure(att_entries, own_entries):
    """
    Sharpness (Laplacian variance) before vs after.
    AT&T: blur applied → sharpness drops (noise removed).
    Own class: no blur → sharpness unchanged (preserved).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Sharpness Before vs After — Proves Conditional Denoising",
                 fontsize=11, fontweight="bold")

    for ax, (entries, stream) in zip(axes, [
        (att_entries, "AT&T ORL"),
        (own_entries, "Own Class")
    ]):
        if not entries:
            ax.set_visible(False); continue

        before_v, after_v = [], []
        for e in entries[:80]:
            raw  = load_gray(e["path"])
            before_v.append(sharpness(raw))
            proc, _, _ = preprocess_one(raw, e["subject"])
            after_v.append(sharpness(proc))

        x = np.arange(len(before_v)); w = 0.4
        ax.bar(x-w/2, before_v, w, label="Before", color="#5b9bd5", alpha=0.8)
        ax.bar(x+w/2, after_v,  w, label="After",  color="#70ad47", alpha=0.8)
        ax.axhline(100, color="red", linestyle="--", linewidth=1,
                   label="Blur threshold (100)")
        mb, ma = np.mean(before_v), np.mean(after_v)
        ax.set_title(f"{stream}\nBefore mean={mb:.0f}  After mean={ma:.0f}",
                     fontsize=10)
        ax.set_xlabel("Image index"); ax.set_ylabel("Laplacian Variance")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig09_sharpness_before_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print("  ✅ fig09_sharpness_before_after.png")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def collect_entries(raw_dir):
    att, own = [], []
    subjects = sorted([d for d in os.listdir(raw_dir)
                       if os.path.isdir(os.path.join(raw_dir, d))])
    for subj in subjects:
        subj_path = os.path.join(raw_dir, subj)
        files = sorted([f for f in os.listdir(subj_path)
                        if f.lower().endswith(('.pgm','.png','.jpg','.jpeg'))])
        for f in files:
            entry = {"path": os.path.join(subj_path, f),
                     "subject": subj, "fname": f}
            (att if is_att(subj) else own).append(entry)
    return att, own, subjects


def main():
    print("\n" + "=" * 60)
    print("  PHASE 2 — PREPROCESSING PIPELINE")
    print("=" * 60)

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
        print(f"\n🗑️  Cleared old {OUT_DIR}/")

    att_entries, own_entries, subjects = collect_entries(RAW_DIR)
    all_entries = att_entries + own_entries

    print(f"\n📂 Raw: {RAW_DIR}/")
    print(f"   AT&T    : {len(att_entries)}")
    print(f"   Own     : {len(own_entries)}")
    print(f"   Total   : {len(all_entries)}")
    print(f"\n🎯 Target: {TARGET_W}×{TARGET_H}  |  Split: 80/20  |  Seed: {RANDOM_SEED}")

    print(f"\n📊 Generating report figures...")
    save_pipeline_figure(att_entries, own_entries)
    save_multi_subject_pipeline(att_entries)
    save_histogram_comparison(att_entries, own_entries)
    save_sharpness_figure(att_entries, own_entries)

    print(f"\n⚙️  Processing subjects...\n")
    print(f"{'Subject':<16} {'Stream':<10} {'Total':>6} {'Train':>7} "
          f"{'Test':>6} {'NoFace':>8} {'Denoise':>9}")
    print("─" * 65)

    by_subj = defaultdict(list)
    for e in all_entries:
        by_subj[e["subject"]].append(e)

    total_train = total_test = total_no_face = 0

    for subj in subjects:
        entries    = by_subj[subj]
        stream     = "AT&T" if is_att(subj) else "OwnClass"
        random.shuffle(entries)
        split_at   = max(1, int(len(entries) * TRAIN_RATIO))
        train_e    = entries[:split_at]
        test_e     = entries[split_at:]
        no_face    = 0

        for split_name, split_entries in [("train", train_e), ("test", test_e)]:
            out_dir = os.path.join(OUT_DIR, split_name, subj)
            os.makedirs(out_dir, exist_ok=True)
            for e in split_entries:
                raw = load_gray(e["path"])
                proc, _, det = preprocess_one(raw, subj)
                if not det:
                    no_face += 1
                out_name = os.path.splitext(e["fname"])[0] + ".png"
                cv2.imwrite(os.path.join(out_dir, out_name), proc)

        denoised_label = "Yes" if is_att(subj) else "No"
        print(f"{subj:<16} {stream:<10} {len(entries):>6} {len(train_e):>7} "
              f"{len(test_e):>6} {no_face:>8} {denoised_label:>9}")
        total_train   += len(train_e)
        total_test    += len(test_e)
        total_no_face += no_face

    print("─" * 65)
    print(f"{'TOTAL':<16} {'':<10} {total_train+total_test:>6} "
          f"{total_train:>7} {total_test:>6} {total_no_face:>8}")

    print(f"""
{'='*60}
  PREPROCESSING COMPLETE
{'='*60}
  Output    : {OUT_DIR}/  (train: {total_train}  test: {total_test})
  Haar fallback used: {total_no_face} images
  Figures   : {FIGURES_DIR}/
    fig06 = Raw vs Processed (per stream)
    fig07 = Multi-subject consistency (5 subjects)
    fig08 = Pixel histogram before vs after
    fig09 = Sharpness before vs after

  Next step : py src/02_train.py
{'='*60}
""")


if __name__ == "__main__":
    main()
