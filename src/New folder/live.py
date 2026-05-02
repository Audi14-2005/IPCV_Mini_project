# =============================================================
# 05_recognize_live.py
# PURPOSE:
#   Live webcam face recognition + attendance logging
#
# RUN:
#   py src/05_recognize_live.py
# =============================================================

import cv2
import numpy as np
import joblib
import os
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_DIR = "models"
ATTENDANCE_DIR = "attendance_logs"

UNKNOWN_THRESHOLD = 0.10

# Haar Cascade
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(CASCADE_PATH)

os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────

def mark_attendance(name):
    file_path = os.path.join(ATTENDANCE_DIR, "attendance.csv")

    now = datetime.now()
    time_str = now.strftime("%H:%M:%S")
    date_str = now.strftime("%Y-%m-%d")

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    # Avoid duplicate entries
    if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
        new_entry = pd.DataFrame([[name, date_str, time_str]],
                                 columns=["Name", "Date", "Time"])
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_csv(file_path, index=False)


def preprocess_face(face):
    face = cv2.resize(face, (92, 112))
    return face.flatten()


def main():
    print("\n🎥 Starting Live Recognition...\n")

    # Load models
    pca         = joblib.load(os.path.join(MODEL_DIR, "pca_model.pkl"))
    svm_model   = joblib.load(os.path.join(MODEL_DIR, "svm_model.pkl"))
    class_names = joblib.load(os.path.join(MODEL_DIR, "class_names.pkl"))

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(50, 50)
        )

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            face_vec = preprocess_face(face)
            face_pca = pca.transform([face_vec])

            prob = svm_model.predict_proba(face_pca)[0]
            max_prob = np.max(prob)

            if max_prob < UNKNOWN_THRESHOLD:
                label = "Unknown"
                color = (0, 0, 255)
            else:
                label = class_names[np.argmax(prob)]
                color = (0, 255, 0)

                mark_attendance(label)

            text = f"{label} ({max_prob:.2f})"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()