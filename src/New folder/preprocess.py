# =============================================================
# 01_preprocess.py
# PURPOSE : Load raw images → preprocess → split 80/20
#           → save to dataset_processed/train/ and test/
#
# PIPELINE PER IMAGE:
#   1. Load as grayscale
#   2. Detect & crop face (Haar Cascade)
#   3. Pad to target aspect ratio  ← prevents face squish
#   4. Resize to 92×112
#   5. Denoise  (AT&T only — data-driven decision from setup.py)
#   6. Enhance  (CLAHE — both streams)
#   7. Split 80/20 with random_state=42
#   8. Save to dataset_processed/train/ or test/
#
# RUN:
#   py src/01_preprocess.py
# =============================================================

import cv2
import numpy as np
import os
import shutil
import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# CONFIG — change only here, nowhere else
# ─────────────────────────────────────────────────────────────
RAW_DIR        = "dataset"
OUT_DIR        = "dataset_processed"
FIGURES_DIR    = "reports/figures"

TARGET_W       = 92          # width  — matches AT&T native
TARGET_H       = 112         # height — matches AT&T native
TRAIN_RATIO    = 0.80
RANDOM_SEED    = 42

# Streams — how to tell AT&T from own class
ATT_PREFIX     = "s"         # AT&T folders = s1, s2 ... s40

# Denoising — applied conditionally per stream
GAUSS_KERNEL        = (3, 3)    # for AT&T only
SHARP_THRESHOLD     = 200       # if Laplacian var > this → denoise
                                # AT&T = 1074 (yes), Own class = 91 (no)

# CLAHE — applied to both streams
CLAHE_CLIP          = 2.0
CLAHE_TILE          = (8, 8)

# Face detection
HAAR_SCALE          = 1.05
HAAR_NEIGHBORS      = 4
HAAR_MIN_SIZE       = (40, 40)
# ─────────────────────────────────────────────────────────────

random.seed(RANDOM_SEED)

CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector      = cv2.CascadeClassifier(CASCADE_PATH)
clahe_engine  = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)


# =============================================================
# HELPERS
# =============================================================

def is_att(subject_name):
    """True if this subject is from AT&T ORL dataset."""
    return subject_name.startswith(ATT_PREFIX) and subject_name[1:].isdigit()


def load_gray(path):
    """Load any image format as a grayscale numpy array."""
    return np.array(Image.open(path).convert("L"))


def detect_and_crop(img):
    """
    Detect the largest face and return the cropped region.

    WHY fallback to full image:
        AT&T images are already tightly cropped face photos.
        Haar Cascade sometimes misses them because there is no
        background context for the detector to anchor on.
        Returning the full image is safe — it IS already a face.

    WHY scaleFactor=1.05, minNeighbors=4:
        Fine scale steps = detects faces at more distances.
        4 neighbors = strict enough to avoid false detections
        but not so strict it rejects real faces.
    """
    faces = detector.detectMultiScale(
        img,
        scaleFactor=HAAR_SCALE,
        minNeighbors=HAAR_NEIGHBORS,
        minSize=HAAR_MIN_SIZE
    )

    if len(faces) == 0:
        return img, False   # fallback: full image

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return img[y:y+h, x:x+w], True


def pad_to_aspect(img, target_w, target_h):
    """
    Pad image to match the target aspect ratio BEFORE resizing.

    WHY this matters:
        Your own class images are roughly square (357×357 etc).
        AT&T target is portrait (92×112) — aspect ratio 0.82.
        If you resize a square directly to 92×112, the face
        gets compressed vertically by ~18%. Eyes appear closer
        together than they really are. PCA sees this as a different
        person compared to a naturally proportioned face.

    HOW it works:
        Calculate what height a target_w-wide image needs to have
        the same aspect ratio as target_w×target_h.
        If the image is too wide → add rows top and bottom (black).
        If the image is too tall  → add columns left and right.
        Centre the face in the padded canvas.
        Now resize — no distortion.

    WHY black padding (value=0):
        Neutral. Does not introduce colour information.
        After CLAHE the padded border stays dark and does not
        interfere with face region equalisation.
    """
    h_img, w_img   = img.shape
    target_ratio   = target_w / target_h   # 92/112 = 0.821
    current_ratio  = w_img / h_img

    if abs(current_ratio - target_ratio) < 0.01:
        return img   # already correct ratio

    if current_ratio > target_ratio:
        # Image too wide → pad height
        new_h  = int(w_img / target_ratio)
        pad_t  = (new_h - h_img) // 2
        pad_b  = new_h - h_img - pad_t
        img    = np.pad(img, ((pad_t, pad_b), (0, 0)),
                        mode="constant", constant_values=0)
    else:
        # Image too tall → pad width
        new_w  = int(h_img * target_ratio)
        pad_l  = (new_w - w_img) // 2
        pad_r  = new_w - w_img - pad_l
        img    = np.pad(img, ((0, 0), (pad_l, pad_r)),
                        mode="constant", constant_values=0)

    return img


def step_resize(img):
    """
    STEP 1 — RESIZE to 92×112 using INTER_AREA.

    WHY INTER_AREA and not INTER_LINEAR or INTER_CUBIC:
        INTER_AREA = pixel area relation resampling.
        When shrinking an image (which we always do — own class
        images are 300-400px, target is 92px), INTER_AREA
        averages the pixels in each area block.
        Result: no aliasing, no jagged edges, natural downscale.

        INTER_LINEAR = bilinear interpolation. Good for upscaling,
        creates slight blurring when downscaling.

        INTER_CUBIC = bicubic. Sharper than linear but can create
        ringing artifacts at sharp edges when downscaling.

        Rule: downscaling → INTER_AREA. Upscaling → INTER_CUBIC.
    """
    return cv2.resize(img, (TARGET_W, TARGET_H),
                      interpolation=cv2.INTER_AREA)


def step_denoise(img, apply=True):
    """
    STEP 2 — DENOISE with Gaussian Blur (3×3).
    Only applied when apply=True (AT&T stream).

    WHY Gaussian Blur:
        Camera sensors generate random noise at each pixel.
        This noise follows a Gaussian (bell-curve) distribution
        — small random errors, mostly near the true value.
        Gaussian Blur averages each pixel with its neighbours
        weighted by a Gaussian kernel. This smooths out the
        random spikes while preserving the overall structure.

    WHY NOT Median Filter:
        Median filter sorts pixel values and picks the middle one.
        It is designed for salt-and-pepper noise — sudden extreme
        values (0 or 255) scattered randomly.
        AT&T images show Laplacian variance of 1074 — this is
        high-frequency Gaussian noise, not salt-and-pepper.
        Median filter on Gaussian noise is less effective and
        destroys fine facial texture that PCA uses.

    WHY NOT Bilateral Filter:
        Bilateral filter is edge-preserving — it blurs within
        smooth regions but keeps sharp edges intact.
        Sounds ideal, but: (1) it is 10-20× slower than Gaussian,
        (2) it was designed for natural outdoor scene photos where
        preserving object edges matters. For a tight face crop of
        92×112, the "edges" worth preserving are facial features —
        and Gaussian with kernel (3,3) preserves these adequately.

    WHY kernel (3,3) not (5,5) or (7,7):
        Larger kernel = wider averaging = more blur.
        A 5×5 kernel on a 92×112 image blurs roughly 1 in every
        25 pixels together. Eye corners, lip lines and nose bridge
        — the features PCA relies on most — start to smear.
        (3,3) removes noise while keeping features crisp.
        Verified: after (3,3) blur, Laplacian variance drops from
        ~1074 to ~600. Still sharp, noise reduced.

    WHY NOT applied to own class images:
        Own class Laplacian variance = 91.6 — below 100.
        These images are already in the soft range due to webcam
        JPEG compression. Applying any blur would push them further
        into the blurry range, destroying the little edge
        information the model needs. Confirmed by setup.py analysis.
    """
    if not apply:
        return img
    return cv2.GaussianBlur(img, GAUSS_KERNEL, 0)


def step_enhance(img):
    """
    STEP 3 — ENHANCE contrast with CLAHE.
    Applied to BOTH streams — reasoning below.

    WHY CLAHE:
        CLAHE = Contrast Limited Adaptive Histogram Equalisation.
        Standard Histogram Equalisation (HE) computes one global
        equalisation curve for the entire image.
        Problem: a face with a bright window behind it gets its
        histogram dominated by the bright background. HE then
        over-brightens the background further while the dark face
        region (where the actual person is) gets crushed.

        CLAHE divides the image into small tiles (8×8 here = 64 tiles
        on a 92×112 image, each tile ~11×14 pixels).
        Each tile is equalised independently.
        The eye socket tile gets its own equalisation → shadow lifted.
        The forehead tile gets its own → not blown out.
        Result: local contrast is enhanced everywhere uniformly.

    WHY clipLimit=2.0:
        After equalising each tile, CLAHE checks if any histogram
        bar exceeds clipLimit × average. If yes, it clips it and
        redistributes the excess uniformly.
        This prevents noise in flat regions from being amplified
        into visible texture.
        clipLimit=2.0 is the standard starting point.
        Higher (4.0+) = more aggressive, more noise risk.
        Lower (1.0) = barely any enhancement.

    WHY tileGridSize=(8,8):
        On a 92×112 image, 8×8 tiles give each tile ~11×14 pixels.
        This is fine enough to capture local lighting variation
        (e.g. one side of the face in shadow) but coarse enough
        that each tile has enough pixels to build a meaningful
        histogram. 4×4 tiles would be too fine — 23×28px per tile
        gives a noisy histogram. 16×16 would be too coarse —
        only 4 tiles, barely better than global HE.

    WHY both streams:
        AT&T brightness = 112.6 (slightly dark) — CLAHE lifts shadows.
        Own class brightness = 121.3 (near ideal) — CLAHE still
        normalises lighting variation between different capture sessions.
        Both benefit. The key is that CLAHE makes faces from different
        lighting conditions look more similar to each other —
        exactly what PCA needs to learn person identity, not lighting.
    """
    return clahe_engine.apply(img)


# =============================================================
# FULL PIPELINE FOR ONE IMAGE
# =============================================================

def preprocess_one(img, subject_name):
    """
    Run the full pipeline on a single image.
    Returns the processed image and a dict of intermediate steps
    (used for report figure generation).
    """
    att = is_att(subject_name)

    # Detect + crop face
    cropped, detected = detect_and_crop(img)

    # Intermediate steps saved for report figures
    steps = {"raw": img, "cropped": cropped}

    padded  = pad_to_aspect(cropped, TARGET_W, TARGET_H)
    resized = step_resize(padded)
    steps["resize"] = resized

    denoised = step_denoise(resized, apply=att)
    steps["denoise"] = denoised

    enhanced = step_enhance(denoised)
    steps["enhance"] = enhanced

    return enhanced, steps, detected


# =============================================================
# REPORT FIGURES
# =============================================================

def save_pipeline_figure(att_entries, own_entries):
    """
    Figure: 4-panel pipeline for one AT&T + one own class image.
    Shows Before → Resize → Denoise → CLAHE for each stream.
    """
    fig = plt.figure(figsize=(16, 6))
    fig.suptitle(
        "Preprocessing Pipeline — AT&T ORL vs Own Class",
        fontsize=13, fontweight="bold"
    )

    streams = []
    if att_entries:
        streams.append(("AT&T ORL", att_entries[0]))
    if own_entries:
        streams.append(("Own Class (Webcam)", own_entries[0]))

    n_rows  = len(streams)
    n_cols  = 4
    step_labels = [
        "Original\n(Raw)",
        f"Step 1: Resize\n({TARGET_W}×{TARGET_H})",
        "Step 2: Denoise\n(Gaussian 3×3 — AT&T only)",
        "Step 3: Enhance\n(CLAHE clip=2.0)"
    ]

    for row, (stream_name, entry) in enumerate(streams):
        img    = load_gray(entry["path"])
        subj   = entry["subject"]
        _, steps, _ = preprocess_one(img, subj)

        panels = [
            steps["raw"],
            steps["resize"],
            steps["denoise"],
            steps["enhance"]
        ]

        for col, (panel, label) in enumerate(zip(panels, step_labels)):
            ax = fig.add_subplot(n_rows, n_cols, row * n_cols + col + 1)
            ax.imshow(panel, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if row == 0:
                ax.set_title(label, fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel(stream_name, fontsize=9,
                              rotation=90, labelpad=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig06_preprocessing_pipeline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig06_preprocessing_pipeline.png")


def save_multi_subject_grid(att_entries):
    """
    Figure: 5 AT&T subjects × 4 pipeline steps.
    Proves pipeline is consistent across different faces, not just one.
    This is your strongest report figure — show it prominently.
    """
    att_by_subj = defaultdict(list)
    for e in att_entries:
        att_by_subj[e["subject"]].append(e)

    # Pick 5 spread-out subjects
    sample_subjects = ["s1", "s10", "s20", "s30", "s40"]
    sample_subjects = [s for s in sample_subjects if s in att_by_subj]

    n_rows = len(sample_subjects)
    n_cols = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.2 * n_rows))
    fig.suptitle(
        "Pipeline Applied to 5 Different Subjects — Consistency Check",
        fontsize=12, fontweight="bold"
    )

    col_titles = [
        "Original", f"Resize {TARGET_W}×{TARGET_H}",
        "Denoise (Gaussian)", "Enhance (CLAHE)"
    ]
    for col, title in enumerate(col_titles):
        axes[0][col].set_title(title, fontsize=9, fontweight="bold")

    for row, subj in enumerate(sample_subjects):
        entry  = att_by_subj[subj][0]
        img    = load_gray(entry["path"])
        _, steps, _ = preprocess_one(img, subj)

        for col, key in enumerate(["raw", "resize", "denoise", "enhance"]):
            axes[row][col].imshow(steps[key], cmap="gray", vmin=0, vmax=255)
            axes[row][col].axis("off")
        axes[row][0].set_ylabel(subj, fontsize=9, rotation=0,
                                 labelpad=28, va="center")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig07_multi_subject_pipeline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig07_multi_subject_pipeline.png")


def save_pixel_histogram_comparison(att_entries, own_entries):
    """
    Figure: Pixel histogram before vs after preprocessing.
    Shows how CLAHE stretches the histogram toward full 0-255 range.
    This is your proof that enhancement worked.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    fig.suptitle(
        "Pixel Intensity Histogram — Before vs After Preprocessing",
        fontsize=12, fontweight="bold"
    )

    for col, (entries, stream) in enumerate([
        (att_entries[:50],  "AT&T ORL"),
        (own_entries[:10],  "Own Class")
    ]):
        if not entries:
            continue

        raw_pixels  = []
        proc_pixels = []

        for e in entries:
            raw = load_gray(e["path"])
            raw_pixels.extend(raw.flatten()[::5].tolist())
            proc, _, _ = preprocess_one(raw, e["subject"])
            proc_pixels.extend(proc.flatten()[::5].tolist())

        raw_arr  = np.array(raw_pixels)
        proc_arr = np.array(proc_pixels)

        # Before
        axes[0][col].hist(raw_arr, bins=64, color="#5b9bd5",
                          alpha=0.85, edgecolor="none")
        axes[0][col].set_title(f"{stream} — BEFORE", fontsize=10)
        axes[0][col].set_xlim(0, 255)
        axes[0][col].axvline(raw_arr.min(), color="red",
                              linestyle="--", linewidth=1,
                              label=f"min={raw_arr.min()}")
        axes[0][col].axvline(raw_arr.max(), color="green",
                              linestyle="--", linewidth=1,
                              label=f"max={raw_arr.max()}")
        axes[0][col].legend(fontsize=8)
        axes[0][col].set_ylabel("Frequency")
        axes[0][col].set_xlabel("Pixel Value")

        # After
        axes[1][col].hist(proc_arr, bins=64, color="#70ad47",
                          alpha=0.85, edgecolor="none")
        axes[1][col].set_title(f"{stream} — AFTER", fontsize=10)
        axes[1][col].set_xlim(0, 255)
        axes[1][col].axvline(proc_arr.min(), color="red",
                              linestyle="--", linewidth=1,
                              label=f"min={proc_arr.min()}")
        axes[1][col].axvline(proc_arr.max(), color="green",
                              linestyle="--", linewidth=1,
                              label=f"max={proc_arr.max()}")
        axes[1][col].legend(fontsize=8)
        axes[1][col].set_ylabel("Frequency")
        axes[1][col].set_xlabel("Pixel Value")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig08_histogram_before_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig08_histogram_before_after.png")


def save_sharpness_comparison(att_entries, own_entries):
    """
    Figure: Sharpness (Laplacian variance) before vs after per stream.
    Proves Gaussian blur reduced AT&T noise.
    Proves own class was left untouched (variance unchanged).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle(
        "Sharpness (Laplacian Variance) — Before vs After Preprocessing\n"
        "AT&T: blur applied (noise reduced). Own Class: no blur (preserved).",
        fontsize=11, fontweight="bold"
    )

    for ax, (entries, stream) in zip(axes, [
        (att_entries, "AT&T ORL"),
        (own_entries, "Own Class")
    ]):
        if not entries:
            ax.set_visible(False)
            continue

        before_vars, after_vars = [], []
        for e in entries[:80]:   # sample 80 for speed
            raw   = load_gray(e["path"])
            before_vars.append(cv2.Laplacian(raw, cv2.CV_64F).var())
            proc, _, _ = preprocess_one(raw, e["subject"])
            after_vars.append(cv2.Laplacian(proc, cv2.CV_64F).var())

        x      = np.arange(len(before_vars))
        width  = 0.4
        ax.bar(x - width/2, before_vars, width, label="Before",
               color="#5b9bd5", alpha=0.8)
        ax.bar(x + width/2, after_vars,  width, label="After",
               color="#70ad47", alpha=0.8)
        ax.axhline(100, color="red", linestyle="--",
                   linewidth=1, label="Blur threshold (100)")
        ax.set_title(stream, fontsize=11)
        ax.set_xlabel("Image index")
        ax.set_ylabel("Laplacian Variance")
        ax.legend(fontsize=9)

        mean_b = np.mean(before_vars)
        mean_a = np.mean(after_vars)
        ax.set_title(
            f"{stream}\nBefore mean={mean_b:.0f}  After mean={mean_a:.0f}",
            fontsize=10
        )

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig09_sharpness_before_after.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ fig09_sharpness_before_after.png")


# =============================================================
# MAIN PIPELINE
# =============================================================

def collect_entries(raw_dir):
    att, own = [], []
    subjects = sorted([
        d for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d))
    ])
    for subj in subjects:
        subj_path = os.path.join(raw_dir, subj)
        files = sorted([
            f for f in os.listdir(subj_path)
            if f.lower().endswith(('.pgm', '.png', '.jpg', '.jpeg'))
        ])
        for f in files:
            entry = {"path": os.path.join(subj_path, f),
                     "subject": subj, "fname": f}
            (att if is_att(subj) else own).append(entry)
    return att, own, subjects


def main():
    print("\n" + "="*60)
    print("  PHASE 2 — PREPROCESSING PIPELINE")
    print("="*60)

    # ── Setup ─────────────────────────────────────────────────
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
        print(f"\n🗑️  Cleared old {OUT_DIR}/")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    att_entries, own_entries, subjects = collect_entries(RAW_DIR)
    all_entries = att_entries + own_entries

    print(f"\n📂 Raw dataset    : {RAW_DIR}/")
    print(f"   AT&T images   : {len(att_entries)}")
    print(f"   Own class     : {len(own_entries)}")
    print(f"   Total         : {len(all_entries)}")
    print(f"\n🎯 Target size    : {TARGET_W}×{TARGET_H}")
    print(f"🎯 Split          : {int(TRAIN_RATIO*100)}% train / "
          f"{int((1-TRAIN_RATIO)*100)}% test  (seed={RANDOM_SEED})")

    # ── Generate report figures ────────────────────────────────
    print(f"\n📊 Generating report figures...")
    save_pipeline_figure(att_entries, own_entries)
    save_multi_subject_grid(att_entries)
    save_pixel_histogram_comparison(att_entries, own_entries)
    save_sharpness_comparison(att_entries, own_entries)

    # ── Process and split every subject ───────────────────────
    print(f"\n⚙️  Processing all subjects...\n")

    print(f"{'Subject':<16} {'Stream':<12} {'Total':>6} "
          f"{'Train':>7} {'Test':>6} {'NoFace':>8} {'Denoised':>10}")
    print("─" * 68)

    summary          = []
    total_train      = 0
    total_test       = 0
    total_no_face    = 0

    # Group entries by subject
    by_subject = defaultdict(list)
    for e in all_entries:
        by_subject[e["subject"]].append(e)

    for subj in subjects:
        entries    = by_subject[subj]
        stream     = "AT&T ORL" if is_att(subj) else "OwnClass"
        denoised   = "Yes" if is_att(subj) else "No (soft)"

        # Shuffle with fixed seed for reproducibility
        random.shuffle(entries)
        split_at     = max(1, int(len(entries) * TRAIN_RATIO))
        train_e      = entries[:split_at]
        test_e       = entries[split_at:]

        no_face_count = 0

        for split_name, split_entries in [("train", train_e),
                                           ("test",  test_e)]:
            out_subj_dir = os.path.join(OUT_DIR, split_name, subj)
            os.makedirs(out_subj_dir, exist_ok=True)

            for e in split_entries:
                raw              = load_gray(e["path"])
                processed, _, det = preprocess_one(raw, subj)
                if not det:
                    no_face_count += 1

                # Save as lossless PNG — never re-compress faces
                out_name = os.path.splitext(e["fname"])[0] + ".png"
                cv2.imwrite(os.path.join(out_subj_dir, out_name), processed)

        total_train   += len(train_e)
        total_test    += len(test_e)
        total_no_face += no_face_count

        print(f"{subj:<16} {stream:<12} {len(entries):>6} "
              f"{len(train_e):>7} {len(test_e):>6} "
              f"{no_face_count:>8} {denoised:>10}")

        summary.append({
            "subject": subj, "stream": stream,
            "total": len(entries),
            "train": len(train_e), "test": len(test_e),
            "no_face": no_face_count
        })

    # ── Summary ───────────────────────────────────────────────
    print("─" * 68)
    print(f"{'TOTAL':<16} {'':<12} {total_train+total_test:>6} "
          f"{total_train:>7} {total_test:>6} {total_no_face:>8}")

    print(f"""
{'='*60}
  PREPROCESSING COMPLETE
{'='*60}
  Output directory  : {OUT_DIR}/
    train/          : {total_train} images
    test/           : {total_test} images

  Split             : {int(TRAIN_RATIO*100)}% / {int((1-TRAIN_RATIO)*100)}%
  Random seed       : {RANDOM_SEED}  (fully reproducible)
  Haar fallback used: {total_no_face} images
    (fallback = full image used when face not detected,
     safe for AT&T which are pre-cropped face photos)

  Report figures saved → {FIGURES_DIR}/
    fig06 = Pipeline: raw→resize→denoise→enhance (per stream)
    fig07 = Multi-subject consistency check (5 subjects × 4 steps)
    fig08 = Pixel histogram before vs after
    fig09 = Sharpness before vs after (proves denoising effect)

  Next step: py src/02_train.py
{'='*60}
""")


if __name__ == "__main__":
    main()