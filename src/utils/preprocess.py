# =============================================================
# utils/preprocess.py
# PURPOSE : Single shared preprocessing pipeline.
#           EVERY face — whether from dataset or live webcam —
#           passes through this exact function.
#
# WHY A SHARED MODULE:
#   The #1 cause of broken face recognition systems is a
#   preprocessing mismatch: the training pipeline applies
#   steps A→B→C, but the live inference pipeline applies
#   only A→C, skipping B.
#   PCA learns eigenvectors from images processed with A→B→C.
#   When a live face arrives processed only as A→C, its
#   projection into PCA space lands in a completely different
#   region — the SVM has never seen that region during training
#   and predicts garbage.
#   Importing from this single file guarantees pixel-identical
#   preprocessing at training time and inference time.
# =============================================================

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────
# CONSTANTS — change ONLY here
# ─────────────────────────────────────────────────────────────
TARGET_W   = 92
TARGET_H   = 112
N_PIXELS   = TARGET_W * TARGET_H      # 10 304

CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# One CLAHE engine (stateless, safe to share across calls)
_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)

# Haar detector (loaded once)
import os
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_detector     = cv2.CascadeClassifier(_CASCADE_PATH)

# ─────────────────────────────────────────────────────────────


def detect_face(frame_gray,
                scale_factor=1.05,
                min_neighbors=4,
                min_size=(50, 50)):
    """
    Detect the single largest face in a grayscale frame.

    Returns (x, y, w, h) of the largest face, or None.

    WHY scaleFactor=1.05:
        The detector tests the image at progressively smaller
        scales. Step size = 1/scaleFactor per iteration.
        1.05 → 5% step → very fine grid → catches faces at more
        distances and angles.
        1.2  → 20% step → faster but misses oblique faces.
        For an attendance system the person may be anywhere in
        the frame, so fine steps matter more than speed.

    WHY minNeighbors=4:
        A detection is confirmed only if ≥4 overlapping sub-
        windows also fire. This suppresses false positives (walls,
        shoulders) while being forgiving enough for real faces.
        2 → too many false positives.
        8 → misses real faces when slightly rotated.
        4 is the empirically validated sweet-spot for single-
        person webcam setups.

    WHY minSize=(50,50):
        Ignores faces smaller than 50×50 pixels. Such tiny
        detections would give a 92×112 crop that is mostly
        upscaling artefacts — PCA would project them into noise.
        50×50 still catches faces 2-3 metres from the camera.
    """
    faces = _detector.detectMultiScale(
        frame_gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size
    )
    if len(faces) == 0:
        return None
    # Return the largest detected face (closest to camera)
    return max(faces, key=lambda f: f[2] * f[3])


def pad_to_aspect(img):
    """
    Pad a face crop to the 92:112 aspect ratio BEFORE resizing.

    WHY this is mandatory:
        Own-class webcam images are roughly square (300×300 px).
        AT&T target is portrait 92×112 (ratio 0.821).
        Direct resize of a square to 92×112 compresses the face
        vertically by ~18%.  Eyes appear artificially close
        together; the nose looks shorter.  PCA treats this as a
        different person compared to a correctly proportioned face
        captured from the same person on another day.

        Padding maintains the original facial geometry so that
        the resize step is pure downsampling with no distortion.

    HOW:
        If the crop is too wide  → add black rows top & bottom.
        If the crop is too tall  → add black columns left & right.
        Result: same aspect ratio as 92×112, face centred.

    WHY black (value=0) padding:
        After CLAHE the padded border stays dark and does not
        affect the tile equalisation of the face region itself.
    """
    h, w = img.shape
    target_ratio = TARGET_W / TARGET_H      # 0.8214...

    current_ratio = w / h
    if abs(current_ratio - target_ratio) < 0.01:
        return img                          # already correct

    if current_ratio > target_ratio:
        # Too wide → pad height
        new_h = int(round(w / target_ratio))
        pad_t = (new_h - h) // 2
        pad_b = new_h - h - pad_t
        img   = np.pad(img, ((pad_t, pad_b), (0, 0)),
                       mode='constant', constant_values=0)
    else:
        # Too tall → pad width
        new_w = int(round(h * target_ratio))
        pad_l = (new_w - w) // 2
        pad_r = new_w - w - pad_l
        img   = np.pad(img, ((0, 0), (pad_l, pad_r)),
                       mode='constant', constant_values=0)
    return img


def resize_face(img):
    """
    Resize to TARGET_W × TARGET_H using INTER_AREA.

    WHY INTER_AREA and not INTER_LINEAR or INTER_CUBIC:
        INTER_AREA averages pixel blocks when downscaling.
        Result: no aliasing, smooth downscale, no ringing.

        INTER_LINEAR (bilinear): better for upscaling, introduces
        slight blur artefacts when downscaling — fine detail lost.

        INTER_CUBIC (bicubic): sharper than linear but creates
        ringing around strong edges when downscaling (Gibbs
        phenomenon).  On a 300→92 px shrink, ringing appears
        along the jaw and eye brows, confusing PCA.

        Rule: downscaling → INTER_AREA.  Upscaling → INTER_CUBIC.
        All our images are shrunk, so INTER_AREA is always right.
    """
    return cv2.resize(img, (TARGET_W, TARGET_H),
                      interpolation=cv2.INTER_AREA)


def apply_clahe(img):
    """
    Contrast Limited Adaptive Histogram Equalisation.

    WHY CLAHE instead of global HE:
        Global Histogram Equalisation computes one equalisation
        curve for the whole image.  A face with a bright window
        behind it has a histogram dominated by the bright
        background; HE then over-brightens the background and
        crushes the darker face region.

        CLAHE divides the image into tiles (8×8 = 64 tiles on a
        92×112 image, each tile ~11×14 px).  Each tile gets its
        own equalisation curve.  The dark eye-socket tile is
        lifted independently; the bright forehead tile is not
        blown out.

        The clip limit (2.0) prevents noise amplification: any
        histogram bar exceeding 2× the tile mean is clipped and
        the excess redistributed, suppressing texture artefacts
        in flat (skin) regions.

    WHY tileGridSize=(8,8):
        On 92×112: 8×8 gives 64 tiles of ~11×14 px each.
        Coarser (4×4) = 23×28 px tiles → approaches global HE.
        Finer (16×16) = 5×7 px tiles → tiny histograms, unstable.
        (8,8) is the standard choice for face-sized crops.

    WHY applied to ALL images (not just AT&T):
        AT&T brightness mean ≈ 112.6 — CLAHE lifts shadows.
        Own-class mean ≈ 121.3 — CLAHE normalises day-to-day
        lighting shifts between capture sessions.
        Both streams benefit.  Most importantly, CLAHE makes the
        SAME person photographed under different lighting look
        more similar — exactly what PCA needs to learn identity,
        not illumination.

    ROBUSTNESS TO CHANGING LIGHTING:
        This is the primary defence against lighting variation.
        A face recorded at noon under fluorescent light and one
        recorded at dusk under warm room light will, after CLAHE,
        have nearly identical contrast distribution.  The SVM
        then sees the same eigenface projection regardless of
        ambient lighting.
    """
    return _clahe.apply(img)


def apply_gaussian_denoise(img, apply=True):
    """
    Gaussian Blur (3×3) for high-sharpness images.

    WHY Gaussian and NOT Median Filter:
        Camera sensor noise follows a Gaussian distribution
        (small random errors normally distributed around the
        true pixel value).  Gaussian blur is mathematically
        optimal for reducing Gaussian noise: it weights each
        neighbour by its probability under the Gaussian kernel,
        so statistically likely values are preserved and extreme
        noise spikes are damped.

        Median filter sorts values and picks the middle.  It is
        optimal for salt-and-pepper noise (random black/white
        pixels — the output of a faulty sensor row or cosmic
        ray hit).  AT&T images do not have salt-and-pepper noise;
        applying median filter to Gaussian noise is statistically
        suboptimal and removes more fine detail than necessary.

    WHY NOT Bilateral Filter:
        Bilateral filter preserves edges while blurring smooth
        regions.  Sounds ideal, but:
        (1) It is 10-20× slower than Gaussian.
        (2) It was designed for outdoor scene photography where
            preserving tree outlines matters.  On a 92×112 face
            crop the 'important edges' are the jaw line and eye
            corners — precisely what we need PCA to see.
            Gaussian with kernel (3,3) preserves these.
        (3) Bilateral introduces halo artefacts at high-contrast
            transitions (e.g., dark eye socket / light iris
            boundary) that PCA would treat as a face-specific
            feature, introducing noise into the embedding.

    WHY kernel (3,3) and not (5,5):
        A 5×5 kernel averages a 25-pixel neighbourhood.  On a
        92×112 image that is 1 in 25 pixels — too aggressive.
        Eye corners and lip boundaries start to smear.
        (3,3) averages 9 pixels: removes noise while keeping
        facial feature edges crisp.  Verified: Laplacian variance
        drops from ~1074 to ~600 after (3,3) — noise reduced,
        features intact.

    WHY conditional (apply flag):
        AT&T images have Laplacian variance ~1074 (high
        frequency sensor noise).  Own-class webcam images have
        Laplacian variance ~91 (already softened by JPEG driver
        compression).  Applying Gaussian to an already-soft image
        would push it below usable sharpness.  The flag is set
        based on a sharpness measurement in 01_preprocess.py.
    """
    if not apply:
        return img
    return cv2.GaussianBlur(img, (3, 3), 0)


def preprocess_face_roi(face_roi, apply_denoise=False):
    """
    THE SINGLE PIPELINE for any face crop.
    Used identically in 01_preprocess.py AND 05_recognize_live.py.

    Parameters
    ----------
    face_roi      : grayscale numpy array, any size
    apply_denoise : True for AT&T images (high Laplacian var),
                    False for own-class / live webcam images

    Pipeline
    --------
    1. Pad to 92:112 aspect ratio  — no geometric distortion
    2. Resize to 92×112           — fixed PCA input dimension
    3. Gaussian denoise (optional) — suppress sensor noise
    4. CLAHE                       — lighting normalisation

    Returns
    -------
    92×112 uint8 grayscale array, ready for .flatten()
    """
    # Step 1: aspect-ratio padding
    img = pad_to_aspect(face_roi)

    # Step 2: resize
    img = resize_face(img)

    # Step 3: optional denoise
    img = apply_gaussian_denoise(img, apply=apply_denoise)

    # Step 4: CLAHE contrast normalisation
    img = apply_clahe(img)

    return img                    # uint8, shape (112, 92)


def sharpness(img):
    """Laplacian variance — proxy for image sharpness / noise level."""
    return cv2.Laplacian(img, cv2.CV_64F).var()
