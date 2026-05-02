"""
save_he_vs_clahe_figure.py
──────────────────────────────────────────────────────────────────────────────
Drop-in addition to 01_preprocess.py.

Generates:  image/fig_he_vs_clahe_comparison.png
Layout:     2 rows (AT&T ORL · Own-class webcam)
            4 cols (Original | Global HE | CLAHE | Histogram overlay)
Metrics printed under each image cell:
    · Std Dev       – pixel intensity spread (higher = better contrast)
    · Pixel range   – max-min (255 = full dynamic range used)
    · Michelson C   – (max-min)/(max+min), perceptual contrast 0–1
    · Laplacian Var – sharpness proxy (should not drop for own-class)
    · Entropy       – information content in bits (higher = more detail)

Call:
    python save_he_vs_clahe_figure.py
    -- or call save_he_vs_clahe_comparison(att_img, own_img, out_path) directly
       from inside 01_preprocess.py after you load your first sample images.
──────────────────────────────────────────────────────────────────────────────
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import os, sys


# ── metric helpers ──────────────────────────────────────────────────────────

def compute_metrics(img: np.ndarray) -> dict:
    """Return a dict of contrast/quality metrics for a uint8 grayscale image."""
    flat  = img.flatten().astype(np.float64)
    mn, mx = int(img.min()), int(img.max())

    # Michelson contrast (perceptual, 0–1)
    michel = (mx - mn) / (mx + mn + 1e-6)

    # Shannon entropy
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    hist     = hist / (hist.sum() + 1e-9)
    entropy  = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))

    # Laplacian variance (sharpness)
    lap_var = float(cv2.Laplacian(img, cv2.CV_64F).var())

    return {
        "std":      float(img.std()),
        "range":    mx - mn,
        "michel":   michel,
        "lap_var":  lap_var,
        "entropy":  entropy,
    }


def metric_label(m: dict) -> str:
    return (
        f"Std={m['std']:.1f}  Range={m['range']}\n"
        f"Michelson={m['michel']:.3f}  Entropy={m['entropy']:.2f} bits\n"
        f"Sharpness(LV)={m['lap_var']:.0f}"
    )


# ── contrast methods ─────────────────────────────────────────────────────────

def apply_global_he(img: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(img)


def apply_clahe(img: np.ndarray,
                clip_limit: float = 2.0,
                tile_grid: tuple  = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img)


# ── figure builder ───────────────────────────────────────────────────────────

def save_he_vs_clahe_comparison(
    att_img:  np.ndarray,
    own_img:  np.ndarray,
    out_path: str = "image/fig_he_vs_clahe_comparison.png",
    dpi:      int = 180,
) -> None:
    """
    Build and save the Global HE vs CLAHE comparison figure.

    Parameters
    ----------
    att_img  : uint8 grayscale, already face-cropped AT&T image
    own_img  : uint8 grayscale, already face-cropped own-class image
    out_path : destination PNG path (directory must exist)
    dpi      : output resolution
    """
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)

    COLS  = ["Original", "Global HE\n(rejected)", "CLAHE\n(chosen, ours)"]
    ROWS  = ["AT&T ORL\n(sensor noise)", "Own-class\n(webcam, JPEG)"]
    HCOLS = 4   # image cols + 1 histogram col

    # colour palette – stays readable in B&W print too
    C_ORIG  = "#5b9bd5"   # blue
    C_HE    = "#ed7d31"   # orange  ← rejected method
    C_CLAHE = "#70ad47"   # green   ← chosen method

    fig = plt.figure(figsize=(17, 9))
    fig.patch.set_facecolor("#f8f9fa")

    outer = gridspec.GridSpec(
        2, 1, figure=fig, hspace=0.52,
        top=0.88, bottom=0.04, left=0.03, right=0.97
    )

    for row_idx, (src_img, row_label) in enumerate(
        zip([att_img, own_img], ROWS)
    ):
        src_img = src_img.astype(np.uint8)
        he      = apply_global_he(src_img)
        cl      = apply_clahe(src_img)

        m_orig = compute_metrics(src_img)
        m_he   = compute_metrics(he)
        m_cl   = compute_metrics(cl)

        inner = gridspec.GridSpecFromSubplotSpec(
            1, HCOLS,
            subplot_spec=outer[row_idx],
            wspace=0.08,
            width_ratios=[1, 1, 1, 1.35],
        )

        imgs_metrics = [
            (src_img, m_orig, COLS[0], C_ORIG,  False),
            (he,      m_he,   COLS[1], C_HE,    True),   # True = rejected badge
            (cl,      m_cl,   COLS[2], C_CLAHE, False),
        ]

        for col_idx, (img, m, col_title, color, rejected) in enumerate(imgs_metrics):
            ax = fig.add_subplot(inner[col_idx])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])

            # coloured spine to indicate method
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3.5 if col_idx > 0 else 1.5)

            # column header (first row only)
            if row_idx == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold",
                             color=color, pad=6, linespacing=1.35)

            # REJECTED watermark diagonal text
            if rejected:
                ax.text(0.5, 0.5, "✗ REJECTED", transform=ax.transAxes,
                        fontsize=13, fontweight="bold", color="#ed7d31",
                        alpha=0.30, ha="center", va="center", rotation=28,
                        fontfamily="monospace")

            # metric annotation box below image
            metric_str = metric_label(m)
            ax.text(
                0.5, -0.02, metric_str,
                transform=ax.transAxes,
                fontsize=7.5, ha="center", va="top",
                color="#2d2d2d",
                linespacing=1.55,
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.2,
                    alpha=0.92,
                ),
            )

            # row label on leftmost image
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold",
                              labelpad=8, color="#1a1a2e")

        # ── histogram overlay column ─────────────────────────────────────
        ax_h = fig.add_subplot(inner[3])
        ax_h.set_facecolor("#fdfdfd")

        for img_v, color, lbl, lw, ls in [
            (src_img, C_ORIG,  "Original",  1.4, "-"),
            (he,      C_HE,    "Global HE", 1.8, "--"),
            (cl,      C_CLAHE, "CLAHE",     2.0, "-"),
        ]:
            hist_v = cv2.calcHist([img_v], [0], None, [256], [0, 256]).flatten()
            # smooth slightly for readability
            hist_v = np.convolve(hist_v, np.ones(3)/3, mode="same")
            ax_h.plot(hist_v, color=color, lw=lw, linestyle=ls,
                      label=lbl, alpha=0.88)

        ax_h.set_xlim(0, 255)
        ax_h.set_xlabel("Pixel intensity", fontsize=8)
        ax_h.set_ylabel("Frequency", fontsize=8)
        ax_h.tick_params(labelsize=7)
        ax_h.legend(fontsize=8, loc="upper left", framealpha=0.85)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)
        ax_h.grid(axis="x", color="#e0e0e0", lw=0.6, linestyle=":")

        # annotation: range of CLAHE vs HE
        m_he_r  = m_he["range"]
        m_cl_r  = m_cl["range"]
        m_or_r  = m_orig["range"]
        summary = (
            f"Range: Orig={m_or_r}  HE={m_he_r}  CLAHE={m_cl_r}\n"
            f"Std:   Orig={m_orig['std']:.1f}  "
            f"HE={m_he['std']:.1f}  CLAHE={m_cl['std']:.1f}\n"
            f"Entropy: HE={m_he['entropy']:.2f}  CLAHE={m_cl['entropy']:.2f} bits"
        )
        ax_h.text(
            0.97, 0.97, summary,
            transform=ax_h.transAxes,
            fontsize=7, ha="right", va="top", color="#2d2d2d",
            linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9),
        )

        if row_idx == 0:
            ax_h.set_title("Histogram overlay", fontsize=11,
                           fontweight="bold", color="#444444", pad=6)

    # ── main figure title ────────────────────────────────────────────────
    fig.text(
        0.5, 0.955,
        "Global Histogram Equalisation vs CLAHE — Why We Chose CLAHE",
        ha="center", va="top",
        fontsize=14, fontweight="bold", color="#1a1a2e",
    )

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✅ Saved: {out_path}")


# ── standalone runner (for testing outside 01_preprocess.py) ────────────────

def _load_gray(path: str) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("L"))


if __name__ == "__main__":
    # ── Adjust these two paths to any one image from each source ────────
    ATT_SAMPLE = "dataset/s1/1.pgm"        # any AT&T .pgm
    OWN_SAMPLE = "dataset/audi/0001.png" # any own-class image
    OUT_PATH   = "image/fig_he_vs_clahe_comparison.png"
    # ────────────────────────────────────────────────────────────────────

    # Try to use the shared preprocess pipeline to get a clean crop first
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
        from utils.preprocess import detect_face, preprocess_face_roi

        def load_and_crop(path, subject):
            img = _load_gray(path)
            face = detect_face(img, min_size=(40, 40))
            if face is not None:
                x, y, w, h = face
                img = img[y:y+h, x:x+w]
            # resize to 92x112 without CLAHE (we want the raw crop for comparison)
            img = cv2.resize(img, (92, 112), interpolation=cv2.INTER_AREA)
            return img

        att_img = load_and_crop(ATT_SAMPLE, "s1")
        own_img = load_and_crop(OWN_SAMPLE, "audi")
        print("✅ Loaded images via shared pipeline (face-cropped, resized, no CLAHE)")

    except Exception as e:
        print(f"⚠  Could not use shared pipeline ({e}), falling back to raw load + resize")
        att_img = cv2.resize(_load_gray(ATT_SAMPLE), (92, 112), interpolation=cv2.INTER_AREA)
        own_img = cv2.resize(_load_gray(OWN_SAMPLE),  (92, 112), interpolation=cv2.INTER_AREA)

    save_he_vs_clahe_comparison(att_img, own_img, out_path=OUT_PATH)
    print(f"\nFigure saved to: {OUT_PATH}")
    print("Add to LaTeX:  \\includegraphics[width=\\textwidth]{image/fig_he_vs_clahe_comparison.png}")