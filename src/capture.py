# =============================================================
# capture.py
# PURPOSE : Capture new student face images via webcam.
#           Saves grayscale face crops to dataset/<name>/
#
# HOW TO USE:
#   py src/capture.py
#   Enter student name when prompted
#   Press SPACE to capture a frame
#   Press Q to quit / finish
# =============================================================

import cv2
import os
import time
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils.preprocess import detect_face

DATASET_DIR     = "dataset"
CAPTURES_TARGET = 20          # Minimum 20 for a robust own-class entry
MIN_FACE_PX     = 60          # Ignore faces smaller than 60×60 px


def get_student_name():
    print("\n" + "=" * 52)
    print("   FACE CAPTURE — New Student Registration")
    print("=" * 52)
    while True:
        name = input("\n  Enter student name (use _ for spaces): ").strip()
        if not name:
            print("  ❌ Name cannot be empty."); continue
        if " " in name:
            print("  ❌ Use underscore instead of space."); continue
        if not all(c.isalnum() or c == "_" for c in name):
            print("  ❌ Only letters, numbers and underscores."); continue
        save_dir = os.path.join(DATASET_DIR, name)
        if os.path.exists(save_dir):
            existing = len([f for f in os.listdir(save_dir)
                            if f.lower().endswith(('.png', '.jpg', '.pgm'))])
            print(f"\n  ⚠️  '{name}' already has {existing} images.")
            if input("  Add more? (y/n): ").strip().lower() != "y":
                continue
        return name


def draw_overlay(frame, face, count, existing, target, student_name):
    h_f, w_f = frame.shape[:2]

    # Header
    cv2.rectangle(frame, (0, 0), (w_f, 52), (20, 20, 20), -1)
    cv2.putText(frame, f"Capturing: {student_name}",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(frame, "SPACE = Save    Q = Done",
                (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 160, 160), 1)

    if face is not None:
        x, y, w, h = face
        color = (0, 220, 80)
        # Corner bracket box
        cl = int(min(w, h) * 0.20)
        for pt, dirs in [((x, y), (1, 1)), ((x+w, y), (-1, 1)),
                          ((x, y+h), (1, -1)), ((x+w, y+h), (-1, -1))]:
            cv2.line(frame, pt, (pt[0]+dirs[0]*cl, pt[1]), color, 2)
            cv2.line(frame, pt, (pt[0], pt[1]+dirs[1]*cl), color, 2)
        cv2.putText(frame, f"{w}x{h}px", (x+w+6, y+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    else:
        msg = "No face detected"
        tw = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
        cv2.putText(frame, msg, ((w_f-tw)//2, h_f//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 50, 255), 2)

    # Progress bar
    bx, by, bw, bh = 20, h_f-30, w_f-40, 16
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (40, 40, 40), -1)
    new_count = count - existing
    if target > 0:
        filled = int(bw * min(new_count / target, 1.0))
        cv2.rectangle(frame, (bx, by), (bx+filled, by+bh), (60, 200, 100), -1)
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (100, 100, 100), 1)
    cv2.putText(frame, f"New captures: {new_count} / {target}",
                (bx + bw//2 - 70, by+12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return frame


def capture_faces(student_name):
    save_dir = os.path.join(DATASET_DIR, student_name)
    os.makedirs(save_dir, exist_ok=True)

    existing = len([f for f in os.listdir(save_dir)
                    if f.lower().endswith(('.png', '.jpg', '.pgm'))])
    count = existing

    print(f"\n  📁 Saving to  : {save_dir}/")
    print(f"  🎯 Target     : {CAPTURES_TARGET} new images")
    print(f"  📸 Existing   : {existing}")
    print(f"  Vary angle, expression, distance between shots.\n")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("  ❌ Cannot open webcam."); return

    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    flash_until = 0

    while True:
        ret, frame = cam.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face = detect_face(gray, min_size=(MIN_FACE_PX, MIN_FACE_PX))

        if time.time() < flash_until:
            frame = cv2.addWeighted(frame, 0.5,
                                    np.full_like(frame, 255), 0.5, 0)

        display = draw_overlay(frame.copy(), face,
                               count, existing, CAPTURES_TARGET, student_name)
        cv2.imshow(f"Capture — {student_name}", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if face is not None:
                x, y, w, h = face
                face_crop = gray[y:y+h, x:x+w]
                img_name  = f"{count+1:04d}.png"
                cv2.imwrite(os.path.join(save_dir, img_name), face_crop)
                count     += 1
                flash_until = time.time() + 0.12
                print(f"  📸 {img_name}  [{count-existing}/{CAPTURES_TARGET}]")
                if count - existing >= CAPTURES_TARGET:
                    print(f"\n  🎯 Target reached!"); break
            else:
                print("  ⚠  No face — move closer or improve lighting.")
        elif key in (ord('q'), ord('Q')):
            print("\n  👋 Capture ended."); break

    cam.release()
    cv2.destroyAllWindows()

    total_now = len([f for f in os.listdir(save_dir)
                     if f.lower().endswith(('.png', '.jpg', '.pgm'))])
    print(f"\n  Student: {student_name}  |  Total images: {total_now}")
    if total_now < 15:
        print("  ⚠️  < 15 images. Minimum 15 recommended. Run again.")
    else:
        print("  ✅ Good dataset. Ready for preprocessing.")


if __name__ == "__main__":
    os.makedirs(DATASET_DIR, exist_ok=True)
    capture_faces(get_student_name())
