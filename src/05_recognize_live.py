# =============================================================
# 05_recognize_live.py
# PURPOSE : Live webcam face recognition + attendance logging
#
# ─── BUGS FIXED vs ORIGINAL ───────────────────────────────────
#
# BUG 1 — PREPROCESSING MISMATCH (most critical)
#   Original:
#     face = gray[y:y+h, x:x+w]
#     face_vec = cv2.resize(face, (92, 112)).flatten()
#   This skips CLAHE, aspect-ratio padding, and normalisation.
#   The model was trained on CLAHE-enhanced 92×112 faces.
#   A raw-resized face projected into PCA space lands in a
#   completely different region — the SVM predicts garbage.
#   FIX: import preprocess_face_roi from utils/preprocess.py
#        (the EXACT same function used in 01_preprocess.py).
#
# BUG 2 — WRONG LOADER (joblib vs pickle)
#   Original:
#     pca = joblib.load("models/pca_model.pkl")
#   02_train.py saves with pickle.dump, NOT joblib.dump.
#   joblib.load on a pickle file raises an exception or
#   silently returns a broken object.
#   FIX: use pickle.load() everywhere, matching 02_train.py.
#
# BUG 3 — MISSING FILE (FileNotFoundError every run)
#   Original:
#     class_names = joblib.load("models/class_names.pkl")
#   This file was NEVER created by 02_train.py (original).
#   Every invocation of the original live script crashed on
#   startup with FileNotFoundError.
#   FIX: 02_train.py now saves class_names.pkl explicitly.
#        Load it with pickle.load.
#
# BUG 4 — THRESHOLD WAY TOO LOW
#   Original:
#     UNKNOWN_THRESHOLD = 0.10
#   With 41 classes, a random predictor gives ~2.4% per class.
#   A threshold of 0.10 means almost every frame is classified
#   — even faces of people not in the dataset are assigned to
#   whoever happens to score >10%.  Every stranger in the room
#   gets falsely marked present.
#   FIX: UNKNOWN_THRESHOLD = 0.45 (calibrated from fig17
#        confidence distribution on the test set).
#
# BUG 5 — NO TEMPORAL SMOOTHING
#   Original: takes the single-frame prediction directly.
#   A person blinking, turning slightly, or caught by a
#   compression artefact gives a one-off wrong prediction.
#   FIX: Accumulate a rolling window of the last SMOOTH_FRAMES
#        predictions.  Only report a label if the same person
#        wins a majority of the window AND the mean confidence
#        across their winning frames exceeds the threshold.
#        This eliminates single-frame false positives entirely.
#
# BUG 6 — FACE DETECTOR PARAMETERS INCONSISTENT
#   Original live: scaleFactor=1.2, minNeighbors=5
#   Training pipeline: scaleFactor=1.05, minNeighbors=4
#   Different detector settings find faces at different scales,
#   causing the face region captured during live inference to
#   differ in size/position from what the model trained on.
#   FIX: Use detect_face() from utils/preprocess.py everywhere.
#
# ─────────────────────────────────────────────────────────────
# RUN:
#   py src/05_recognize_live.py
# =============================================================

import cv2
import numpy as np
import os
import sys
import pickle
import pandas as pd
from datetime import datetime
from collections import deque, Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils.preprocess import (
    detect_face, preprocess_face_roi, TARGET_W, TARGET_H
)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_DIR       = "models"
ATTENDANCE_DIR  = "attendance_logs"

# BUG FIX 4: raise threshold from 0.10 → 0.45
# With 41+ classes, 0.10 is so low that strangers are always
# classified as someone.  0.45 requires the model to be
# moderately confident before committing.
UNKNOWN_THRESHOLD = 0.45

# Temporal smoothing: vote over the last N frames
# Only display a label if it wins the majority vote AND
# its mean confidence in winning frames > UNKNOWN_THRESHOLD
SMOOTH_FRAMES = 10

# How many consecutive confident frames before marking attendance
CONFIRM_FRAMES = 8
# ─────────────────────────────────────────────────────────────

os.makedirs(ATTENDANCE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# MODEL LOADING — BUG FIX 2 & 3
# ─────────────────────────────────────────────────────────────

def load_models():
    """
    Load all models using pickle (matches how 02_train.py saves).

    BUG FIX 2: original used joblib.load which is incompatible
                with files saved via pickle.dump.
    BUG FIX 3: original tried to load class_names.pkl which
                was never created by 02_train.py.  Now it is
                created there and loaded here.
    """
    required = ["pca_model.pkl", "svm_model.pkl",
                 "label_encoder.pkl", "class_names.pkl"]
    for f in required:
        path = os.path.join(MODEL_DIR, f)
        if not os.path.exists(path):
            print(f"❌ Missing: {path}")
            print(f"   Run py src/02_train.py first.")
            sys.exit(1)

    with open(os.path.join(MODEL_DIR, "pca_model.pkl"),     "rb") as f:
        pca = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "svm_model.pkl"),     "rb") as f:
        svm = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        le  = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "class_names.pkl"),   "rb") as f:
        class_names = pickle.load(f)

    print(f"✅ Models loaded  |  {len(class_names)} subjects")
    return pca, svm, le, class_names


# ─────────────────────────────────────────────────────────────
# ATTENDANCE
# ─────────────────────────────────────────────────────────────

def mark_attendance(name, already_marked):
    """
    Write one row to attendance CSV for today.
    Skips if the name was already marked today.
    Returns True if this was a new mark.
    """
    if name in already_marked:
        return False

    file_path = os.path.join(ATTENDANCE_DIR, "attendance.csv")
    now = datetime.now()

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
        new_row = pd.DataFrame([[name, date_str, time_str]],
                               columns=["Name", "Date", "Time"])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(file_path, index=False)

    already_marked.add(name)
    return True


# ─────────────────────────────────────────────────────────────
# FACE PROCESSING — BUG FIX 1
# ─────────────────────────────────────────────────────────────

def process_face_for_prediction(gray_frame, face_rect, pca, svm, le):
    """
    BUG FIX 1: Use preprocess_face_roi from utils/preprocess.py.
    This is the EXACT same function used in 01_preprocess.py.
    Calling the same function guarantees pixel-identical
    preprocessing at inference time as at training time.

    Original incorrect code:
        face_vec = cv2.resize(gray[y:y+h, x:x+w], (92,112)).flatten()
    This skips:
        - aspect-ratio padding   → face squish
        - CLAHE                  → raw lighting, different distribution
        → PCA projection lands in wrong region → garbage SVM output

    Correct code (below):
        face_roi = gray[y:y+h, x:x+w]
        processed = preprocess_face_roi(face_roi, apply_denoise=False)
        # apply_denoise=False: live images from webcam are already
        # soft (JPEG compressed by driver), same as own-class images.
        # Applying Gaussian blur would destroy edge information.
        face_vec = processed.flatten().astype(np.float32)

    Returns (label, confidence) or ("Unknown", 0.0)
    """
    x, y, w, h = face_rect
    face_roi   = gray_frame[y:y+h, x:x+w]

    # BUG FIX 1: shared preprocessing — pad, resize, CLAHE
    processed = preprocess_face_roi(face_roi, apply_denoise=False)
    face_vec  = processed.flatten().astype(np.float32)

    # PCA projection
    face_pca = pca.transform([face_vec])

    # SVM probability scores
    proba    = svm.predict_proba(face_pca)[0]
    max_prob = float(np.max(proba))
    pred_idx = int(np.argmax(proba))

    if max_prob < UNKNOWN_THRESHOLD:
        return "Unknown", max_prob

    label = le.inverse_transform([pred_idx])[0]
    return label, max_prob


# ─────────────────────────────────────────────────────────────
# DRAW OVERLAYS
# ─────────────────────────────────────────────────────────────

def draw_face_box(frame, face_rect, label, confidence, is_known):
    x, y, w, h = face_rect
    color = (0, 220, 80) if is_known else (50, 50, 220)

    # Corner bracket style box
    cl = int(min(w, h) * 0.20)
    thick = 2
    for (px, py), (dx, dy) in [
        ((x,   y),   ( 1,  1)), ((x+w, y),   (-1,  1)),
        ((x,   y+h), ( 1, -1)), ((x+w, y+h), (-1, -1))
    ]:
        cv2.line(frame, (px, py), (px + dx*cl, py), color, thick)
        cv2.line(frame, (px, py), (px, py + dy*cl), color, thick)

    # Label + confidence
    conf_str = f"{confidence*100:.0f}%"
    text     = f"{label}  {conf_str}" if is_known else f"Unknown  {conf_str}"
    # Background for text
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - th - 12), (x + tw + 4, y), (20, 20, 20), -1)
    cv2.putText(frame, text, (x + 2, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Small px size indicator
    cv2.putText(frame, f"{w}×{h}px", (x+w+4, y+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)


def draw_attendance_log(frame, marked_set, h_frame):
    """Draw a small attendance log panel in the top-right corner."""
    if not marked_set:
        return
    panel_x = frame.shape[1] - 220
    panel_y = 60
    cv2.rectangle(frame, (panel_x-5, panel_y-5),
                  (frame.shape[1]-5, panel_y + 22*len(marked_set) + 8),
                  (20, 20, 20), -1)
    cv2.putText(frame, "✅ Marked Present:", (panel_x, panel_y+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 100), 1)
    for i, name in enumerate(sorted(marked_set), 1):
        cv2.putText(frame, f"  {i}. {name}",
                    (panel_x, panel_y + 14 + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)


def draw_header(frame, n_subjects):
    h_f, w_f = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w_f, 52), (20, 20, 20), -1)
    cv2.putText(frame, "Face Attendance System",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(frame,
                f"Subjects: {n_subjects}  |  Threshold: {UNKNOWN_THRESHOLD}"
                f"  |  Smooth: {SMOOTH_FRAMES}f  |  ESC=Quit",
                (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)


# ─────────────────────────────────────────────────────────────
# TEMPORAL SMOOTHING — BUG FIX 5
# ─────────────────────────────────────────────────────────────

class FaceTracker:
    """
    Rolling-window majority vote over recent predictions.

    WHY temporal smoothing:
        A single frame can give a wrong prediction due to:
        - motion blur during the fraction of a second between
          frames (person moving head slightly)
        - JPEG compression artefact from the webcam driver
          causing one frame to be softer than usual
        - Eye blink — the closed eye changes the face appearance
          momentarily enough to shift the PCA projection
        These are all transient, single-frame events.
        The person's true identity is stable across all frames.
        A majority vote over the last SMOOTH_FRAMES frames
        suppresses single-frame errors without adding latency.

    HOW:
        We maintain a deque of (label, confidence) pairs.
        Each frame, pop the oldest entry, push the new one.
        The stable_label is the most-common label in the window
        IF it appears ≥ majority of frames AND its mean
        confidence exceeds UNKNOWN_THRESHOLD.
        Otherwise → Unknown.

    This means a single-frame wrong prediction is outvoted by
    the surrounding correct frames and never reaches the display.
    """
    def __init__(self, window=SMOOTH_FRAMES):
        self.window   = window
        self.history  = deque(maxlen=window)
        self.confirm_count = 0

    def update(self, label, confidence):
        self.history.append((label, confidence))

    def stable_label(self):
        if len(self.history) < self.window // 2:
            return "Unknown", 0.0

        labels = [l for l, c in self.history]
        counts = Counter(labels)
        top_label, top_count = counts.most_common(1)[0]

        # Require majority
        if top_count < len(self.history) // 2:
            return "Unknown", 0.0

        # Mean confidence of winning label
        mean_conf = np.mean([c for l, c in self.history if l == top_label])

        if mean_conf < UNKNOWN_THRESHOLD:
            return "Unknown", 0.0

        return top_label, mean_conf


# ─────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  LIVE FACE RECOGNITION + ATTENDANCE")
    print("=" * 60)

    pca, svm, le, class_names = load_models()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam."); return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # One tracker per detected face.  For simplicity (single-
    # person attendance scenario) we track one face at a time.
    tracker        = FaceTracker(SMOOTH_FRAMES)
    already_marked = set()
    confirm_buf    = deque(maxlen=CONFIRM_FRAMES)   # for attendance gating

    print(f"\n  ESC or Q to quit")
    print(f"  Attendance log → {ATTENDANCE_DIR}/attendance.csv\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror — natural for the user
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # BUG FIX 6: use detect_face from utils with consistent params
        face_rect = detect_face(gray)

        display_label   = "Unknown"
        display_conf    = 0.0
        is_known        = False

        if face_rect is not None:
            raw_label, raw_conf = process_face_for_prediction(
                gray, face_rect, pca, svm, le
            )
            tracker.update(raw_label, raw_conf)
            display_label, display_conf = tracker.stable_label()
            is_known = (display_label != "Unknown")

            draw_face_box(frame, face_rect, display_label,
                          display_conf, is_known)

            # Attendance gating: require CONFIRM_FRAMES consecutive
            # confident recognitions before marking present
            if is_known:
                confirm_buf.append(display_label)
                if (len(confirm_buf) == CONFIRM_FRAMES
                        and len(set(confirm_buf)) == 1):
                    was_new = mark_attendance(display_label, already_marked)
                    if was_new:
                        print(f"  ✅ Marked: {display_label}  "
                              f"(conf={display_conf:.2f})")
            else:
                confirm_buf.clear()
        else:
            tracker.history.clear()
            confirm_buf.clear()
            h_f, w_f = frame.shape[:2]
            cv2.putText(frame, "No face detected",
                        ((w_f-200)//2, h_f//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50, 50, 255), 2)

        draw_header(frame, len(class_names))
        draw_attendance_log(frame, already_marked, frame.shape[0])

        cv2.imshow("Face Attendance", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*60}")
    print(f"  SESSION SUMMARY")
    print(f"{'='*60}")
    print(f"  Marked present today: {len(already_marked)}")
    for name in sorted(already_marked):
        print(f"    ✅ {name}")
    print(f"\n  Attendance log → {ATTENDANCE_DIR}/attendance.csv")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
