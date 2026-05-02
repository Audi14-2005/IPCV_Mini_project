# =============================================================
# capture.py
# PURPOSE : Capture new student face images via webcam
#           Saves directly into dataset/<student_name>/
#
# HOW TO USE:
#   py src/capture.py
#   Enter student name when prompted
#   Press SPACE to capture
#   Press Q to quit / finish
#
# CHANGES FROM V1:
#   - Auto-capture removed. You control every shot with SPACE.
#   - Blur check is now a WARNING only, never blocks saving.
#     (webcam images are naturally softer than the old threshold assumed)
#   - Advanced bounding box with corner brackets + face alignment grid
#   - Live quality meter shows sharpness + brightness as a bar
# =============================================================

import cv2
import os
import time
import numpy as np

# ─────────────────────────────────────────────────────────────
# CONFIG — edit only here
# ─────────────────────────────────────────────────────────────
DATASET_DIR     = "dataset"
CAPTURES_TARGET = 10           # How many photos to take per student
MIN_FACE_SIZE   = (60, 60)     # Smaller = detects faces further away
# ─────────────────────────────────────────────────────────────

CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(CASCADE_PATH)


# =============================================================
# INPUT & VALIDATION
# =============================================================

def get_student_name():
    print("\n" + "="*52)
    print("   FACE CAPTURE — New Student Registration")
    print("="*52)

    while True:
        name = input("\n  Enter student name (use _ for spaces): ").strip()

        if not name:
            print("  ❌ Name cannot be empty.")
            continue
        if " " in name:
            print("  ❌ No spaces. Use underscore. Example: john_doe")
            continue
        if not all(c.isalnum() or c == "_" for c in name):
            print("  ❌ Only letters, numbers and underscores allowed.")
            continue

        save_dir = os.path.join(DATASET_DIR, name)
        if os.path.exists(save_dir):
            existing = len([f for f in os.listdir(save_dir)
                            if f.lower().endswith(('.png','.jpg','.pgm'))])
            print(f"\n  ⚠️  '{name}' already exists with {existing} images.")
            choice = input("  Add more photos to this student? (y/n): ").strip().lower()
            if choice != "y":
                continue

        return name


# =============================================================
# FACE DETECTION
# =============================================================

def detect_face(frame):
    """
    Detect the largest face in the frame.

    WHY scaleFactor=1.05 (not 1.1 or 1.3):
        The detector scans the image at multiple scales (zoom levels).
        1.05 = very fine steps = catches faces at more distances.
        1.3 = coarse steps = faster but misses faces at awkward distances.
        For a capture tool where accuracy matters more than speed, 1.05 is right.

    WHY minNeighbors=4 (not 2 or 8):
        Every face candidate must be confirmed by 4 nearby overlapping detections.
        Too low (2) = hands, walls get detected as faces (false positives).
        Too high (8) = real faces get rejected (false negatives).
        4 is the practical sweet spot for a single-person webcam setup.

    WHY MIN_FACE_SIZE=(60,60) not (80,80):
        80×80 was rejecting faces when the person sat slightly further back.
        60×60 still ignores tiny false detections but gives more room.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=4,
        minSize=MIN_FACE_SIZE
    )

    if len(faces) == 0:
        return None, gray

    # Pick the largest = closest to camera = best quality
    best = max(faces, key=lambda f: f[2] * f[3])
    return best, gray


# =============================================================
# QUALITY MEASUREMENT
# — WARNING only. Never blocks saving.
# =============================================================

def measure_quality(gray_frame, face):
    """
    Measures sharpness and brightness of the detected face region.
    Returns scores (0.0 to 1.0) and a human-readable status.

    WHY Laplacian for sharpness:
        The Laplacian is a second-order image derivative.
        It responds strongly to edges and fine detail.
        Sharp image = lots of strong edges = high variance of Laplacian output.
        Blurry image = edges are smeared = low variance.
        This is the standard blur detection method in computer vision.

    WHY is the threshold now 50 not 80:
        Webcam images are JPEG-compressed in the driver before OpenCV even
        sees them. JPEG compression softens edges slightly.
        The old threshold of 80 was calibrated for high-quality images.
        50 is realistic for 720p webcam output.
        Importantly: this is now a WARNING, not a blocker.
        You see the quality score and decide whether to save or not.

    WHY brightness range 50–210 not 40–220:
        Slightly tighter range. Outside this range the face region
        has lost usable detail (too dark = shadow, too bright = washed out).
        Again — warning only, you decide.
    """
    x, y, w, h = face
    face_roi = gray_frame[y:y+h, x:x+w]

    # Sharpness score
    lap_var       = cv2.Laplacian(face_roi, cv2.CV_64F).var()
    # Normalise to 0–1. Cap at 300 (very sharp = 1.0)
    sharp_score   = min(lap_var / 300.0, 1.0)

    # Brightness score — peaks at 0.5 when brightness = 127 (ideal)
    mean_bright   = face_roi.mean()
    # Distance from ideal centre (127), normalised
    bright_score  = 1.0 - abs(mean_bright - 127) / 127.0
    bright_score  = max(bright_score, 0.0)

    # Overall quality = weighted average
    overall       = (sharp_score * 0.6) + (bright_score * 0.4)

    # Human-readable status
    warnings = []
    if lap_var < 50:
        warnings.append(f"soft ({lap_var:.0f})")
    if mean_bright < 50:
        warnings.append(f"dark ({mean_bright:.0f})")
    elif mean_bright > 210:
        warnings.append(f"bright ({mean_bright:.0f})")

    if warnings:
        status = "⚠ " + ", ".join(warnings) + " — SPACE still saves"
    else:
        status = f"✓ Good  sharp={lap_var:.0f}  bright={mean_bright:.0f}"

    return sharp_score, bright_score, overall, status, mean_bright, lap_var


# =============================================================
# ADVANCED BOUNDING BOX DRAWING
# =============================================================

def draw_corner_box(frame, x, y, w, h, color, thickness=2):
    """
    Draws a corner-bracket style bounding box instead of a plain rectangle.
    Looks professional and focuses attention on the face region.

    Corner length = 20% of the shorter side of the box.
    """
    corner_len = int(min(w, h) * 0.20)
    tl = (x,     y)       # top-left
    tr = (x+w,   y)       # top-right
    bl = (x,     y+h)     # bottom-left
    br = (x+w,   y+h)     # bottom-right

    t = thickness

    # Top-left corner
    cv2.line(frame, tl, (tl[0] + corner_len, tl[1]), color, t)
    cv2.line(frame, tl, (tl[0], tl[1] + corner_len), color, t)
    # Top-right corner
    cv2.line(frame, tr, (tr[0] - corner_len, tr[1]), color, t)
    cv2.line(frame, tr, (tr[0], tr[1] + corner_len), color, t)
    # Bottom-left corner
    cv2.line(frame, bl, (bl[0] + corner_len, bl[1]), color, t)
    cv2.line(frame, bl, (bl[0], bl[1] - corner_len), color, t)
    # Bottom-right corner
    cv2.line(frame, br, (br[0] - corner_len, br[1]), color, t)
    cv2.line(frame, br, (br[0], br[1] - corner_len), color, t)


def draw_face_guide_grid(frame, x, y, w, h, color):
    """
    Draws a rule-of-thirds grid inside the face box.
    Helps the student align their face consistently across captures.
    Thin lines — doesn't clutter the view.

    Rule of thirds: divide face into 3×3 grid.
    Eyes should sit on the top horizontal line.
    Nose tip on the centre.
    This gives PCA consistent facial landmark positions across images.
    """
    alpha_overlay = frame.copy()
    third_w = w // 3
    third_h = h // 3

    # Vertical lines
    cv2.line(alpha_overlay,
             (x + third_w,   y), (x + third_w,   y + h), color, 1)
    cv2.line(alpha_overlay,
             (x + 2*third_w, y), (x + 2*third_w, y + h), color, 1)
    # Horizontal lines
    cv2.line(alpha_overlay,
             (x, y + third_h),   (x + w, y + third_h),   color, 1)
    cv2.line(alpha_overlay,
             (x, y + 2*third_h), (x + w, y + 2*third_h), color, 1)

    # Blend the grid at 40% opacity so it doesn't overwhelm
    cv2.addWeighted(alpha_overlay, 0.4, frame, 0.6, 0, frame)


def draw_centre_crosshair(frame, x, y, w, h, color):
    """
    Small crosshair at the centre of the face box.
    Tells the student to keep their nose at this point.
    """
    cx, cy   = x + w // 2, y + h // 2
    arm      = 8
    cv2.line(frame, (cx - arm, cy), (cx + arm, cy), color, 1)
    cv2.line(frame, (cx, cy - arm), (cx, cy + arm), color, 1)
    cv2.circle(frame, (cx, cy), 3, color, -1)


def draw_quality_bars(frame, sharp_score, bright_score, overall_score, h_frame):
    """
    Draws three horizontal bars at the bottom-left:
      - Sharpness (blue)
      - Brightness (yellow)
      - Overall (green/orange/red depending on score)

    WHY bars not numbers:
        During capture you're looking at your face, not reading numbers.
        A bar that fills up gives instant intuitive feedback.
    """
    bar_x     = 20
    bar_start = h_frame - 130
    bar_w     = 160
    bar_h     = 14
    gap       = 24

    labels = ["Sharpness", "Brightness", "Overall"]
    scores = [sharp_score, bright_score, overall_score]
    colors = [(219, 152, 52), (57, 201, 219), None]   # BGR

    for i, (label, score) in enumerate(zip(labels, scores)):
        by = bar_start + i * gap

        # Background track
        cv2.rectangle(frame, (bar_x, by),
                      (bar_x + bar_w, by + bar_h), (50, 50, 50), -1)

        # Fill colour: green if good, orange if ok, red if bad
        if colors[i]:
            fill_color = colors[i]
        else:
            if score >= 0.65:
                fill_color = (60, 200, 60)
            elif score >= 0.40:
                fill_color = (30, 165, 220)
            else:
                fill_color = (50, 50, 220)

        filled = int(bar_w * score)
        if filled > 0:
            cv2.rectangle(frame, (bar_x, by),
                          (bar_x + filled, by + bar_h), fill_color, -1)

        # Border
        cv2.rectangle(frame, (bar_x, by),
                      (bar_x + bar_w, by + bar_h), (120, 120, 120), 1)

        # Label
        pct = int(score * 100)
        cv2.putText(frame, f"{label}: {pct}%",
                    (bar_x + bar_w + 8, by + bar_h - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)


def draw_progress_bar(frame, count, target, h_frame, w_frame):
    """Bottom-centre progress bar showing captures remaining."""
    bar_x = 20
    bar_y = h_frame - 30
    bar_w = w_frame - 40
    bar_h = 16

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)

    if target > 0:
        filled = int(bar_w * (count / target))
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + filled, bar_y + bar_h), (60, 200, 100), -1)

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), 1)

    label = f"Captured: {count} / {target}"
    cv2.putText(frame, label,
                (bar_x + bar_w // 2 - 60, bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)


def draw_overlay(frame, face, gray, count, target, status_msg, student_name):
    """
    Master overlay function. Composes all visual elements onto the frame.
    """
    h_frame, w_frame = frame.shape[:2]

    sharp_score = bright_score = overall_score = 0.0

    if face is not None:
        x, y, w, h = face

        # Measure quality for bar display
        sharp_score, bright_score, overall_score, _, _, _ = \
            measure_quality(gray, face)

        # Choose colour: green = good quality, orange = warning
        box_color  = (0, 220, 80) if overall_score >= 0.50 else (0, 165, 255)
        grid_color = (180, 180, 180)

        # 1. Face alignment grid (inside box, subtle)
        draw_face_guide_grid(frame, x, y, w, h, grid_color)

        # 2. Corner bracket box (on top of grid)
        draw_corner_box(frame, x, y, w, h, box_color, thickness=2)

        # 3. Centre crosshair
        draw_centre_crosshair(frame, x, y, w, h, box_color)

        # 4. Face size indicator (top-right of box)
        size_label = f"{w}×{h}px"
        cv2.putText(frame, size_label, (x + w + 6, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

        # 5. Status below box
        status_color = (60, 220, 60) if overall_score >= 0.50 else (30, 165, 255)
        cv2.putText(frame, status_msg, (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 1)

    else:
        # No face — show centred instruction
        msg = "No face detected — look at camera"
        tw  = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
        cv2.putText(frame, msg,
                    ((w_frame - tw) // 2, h_frame // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (50, 50, 255), 2)

    # ── Header bar ────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w_frame, 52), (20, 20, 20), -1)
    cv2.putText(frame, f"Capturing: {student_name}",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(frame, "SPACE = Save photo     Q = Done / Quit",
                (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 160, 160), 1)

    # ── Quality bars (bottom-left) ────────────────────────────
    if face is not None:
        draw_quality_bars(frame, sharp_score, bright_score,
                          overall_score, h_frame)

    # ── Progress bar (bottom) ─────────────────────────────────
    draw_progress_bar(frame, count, target, h_frame, w_frame)

    return frame


# =============================================================
# MAIN CAPTURE LOOP
# =============================================================

def capture_faces(student_name):
    save_dir = os.path.join(DATASET_DIR, student_name)
    os.makedirs(save_dir, exist_ok=True)

    existing = len([f for f in os.listdir(save_dir)
                    if f.lower().endswith(('.png', '.jpg', '.pgm'))])
    count = existing

    print(f"\n  📁 Saving to  : {save_dir}/")
    print(f"  🎯 Target     : {CAPTURES_TARGET} new images")
    print(f"  📸 Existing   : {existing} images")
    print(f"\n  ─────────────────────────────────────────────")
    print(f"  SPACE  →  Save the current frame")
    print(f"  Q      →  Quit / finish early")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Quality warnings are shown but NEVER block saving.")
    print(f"  You decide what's good enough.")
    print(f"  Vary your expression, angle, and distance slightly")
    print(f"  across captures — this improves model robustness.")
    print(f"  ─────────────────────────────────────────────\n")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("  ❌ Cannot open webcam. Check connection.")
        return

    # Set webcam resolution
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    status_msg      = "Position your face in the box"
    flash_until     = 0     # timestamp: show capture-flash until this time

    while True:
        ret, frame = cam.read()
        if not ret:
            print("  ❌ Failed to read webcam frame.")
            break

        frame = cv2.flip(frame, 1)   # mirror — more natural

        face, gray = detect_face(frame)

        # Update status message from quality
        if face is not None:
            _, _, _, status_msg, _, _ = measure_quality(gray, face)

        # White flash effect on capture
        if time.time() < flash_until:
            frame = cv2.addWeighted(
                frame, 0.5,
                np.full_like(frame, 255), 0.5, 0
            )

        # Draw all overlays
        display = draw_overlay(
            frame.copy(), face, gray,
            count - existing, CAPTURES_TARGET,
            status_msg, student_name
        )

        cv2.imshow(f"Face Capture — {student_name}", display)

        key = cv2.waitKey(1) & 0xFF

        # ── SPACE: save current face ───────────────────────────
        if key == ord(' '):
            if face is not None:
                x, y, w, h = face
                face_crop  = gray[y:y+h, x:x+w]
                img_name   = f"{count + 1:04d}.png"
                save_path  = os.path.join(save_dir, img_name)
                cv2.imwrite(save_path, face_crop)
                count      += 1
                flash_until = time.time() + 0.12   # 120ms white flash

                # Quality info for terminal log
                _, _, overall, _, bright, sharp = measure_quality(gray, face)
                quality_tag = "✓ good" if overall >= 0.50 else "⚠ check quality"
                print(f"  📸 Saved {img_name}  |  "
                      f"sharp={sharp:.0f}  bright={bright:.0f}  "
                      f"[{count - existing}/{CAPTURES_TARGET}]  {quality_tag}")

                # Done?
                if count - existing >= CAPTURES_TARGET:
                    print(f"\n  🎯 Target of {CAPTURES_TARGET} captures reached!")
                    break
            else:
                print("  ⚠  No face detected. Move closer or improve lighting.")

        # ── Q: quit ───────────────────────────────────────────
        elif key == ord('q') or key == ord('Q'):
            print("\n  👋 Capture ended by user.")
            break

    cam.release()
    cv2.destroyAllWindows()

    # ── Final summary ──────────────────────────────────────────
    total_now = len([f for f in os.listdir(save_dir)
                     if f.lower().endswith(('.png', '.jpg', '.pgm'))])
    new_count = total_now - existing

    print("\n" + "="*52)
    print("  CAPTURE SUMMARY")
    print("="*52)
    print(f"  Student      : {student_name}")
    print(f"  New captures : {new_count}")
    print(f"  Total images : {total_now}")
    print(f"  Location     : {save_dir}/")

    if total_now < 10:
        print(f"\n  ⚠️  Only {total_now} images total.")
        print("  Minimum 10 needed for reliable recognition.")
        print("  Run capture.py again to add more.")
    else:
        print(f"\n  ✅ Good dataset size. Ready for preprocessing.")


# =============================================================
# ENTRY POINT
# =============================================================
if __name__ == "__main__":
    os.makedirs(DATASET_DIR, exist_ok=True)
    student_name = get_student_name()
    capture_faces(student_name)