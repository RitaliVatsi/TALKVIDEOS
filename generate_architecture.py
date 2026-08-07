"""
Architecture diagrams for paper_draft.md
  Left  panel: FakeFormer  (Visual)
  Right panel: LightAudioNet (Audio)
Output: figures/architecture_combined.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec

# ── Palette ─────────────────────────────────────────────────────────────────
BG       = "#F8F9FA"
C_INPUT  = "#3D405B"    # dark slate  — input nodes
C_SPAT   = "#2176AE"    # blue        — spatial stream
C_FREQ   = "#C1121F"    # red         — frequency stream
C_FUSE   = "#2D6A4F"    # green       — fusion/projection
C_TRANS  = "#E76F51"    # orange      — transformer / CLS
C_OUT    = "#5C4D7D"    # purple      — output head
C_MEL    = "#E9762B"    # amber       — mel stream
C_LFCC   = "#1B7F79"    # teal        — LFCC stream
C_GD     = "#6B3FA0"    # violet      — group delay stream
C_CONCAT = "#2D6A4F"    # green       — concat/fusion
ARROW    = "#555555"

# ── Helpers ─────────────────────────────────────────────────────────────────
def box(ax, cx, cy, w, h, color, label, fs=8.2, tc="white", alpha=1.0):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.06", linewidth=1.2,
        edgecolor="white", facecolor=color, alpha=alpha, zorder=3
    )
    ax.add_patch(patch)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold",
            zorder=4, multialignment="center", linespacing=1.4)

def arr(ax, x1, y1, x2, y2, col=ARROW, lw=1.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=lw),
        zorder=5
    )

def side_label(ax, x, y, txt, col, fs=8):
    ax.text(x, y, txt, ha="center", va="center",
            fontsize=fs, color=col, fontweight="bold",
            rotation=90, zorder=6)

# ════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 11))
fig.patch.set_facecolor(BG)

gs = gridspec.GridSpec(1, 2, wspace=0.05,
                       left=0.01, right=0.99, top=0.92, bottom=0.08)

# Panel titles
fig.text(0.255, 0.96,
         "(a)  FakeFormer  —  Dual-Stream Visual Deepfake Detector",
         fontsize=12, fontweight="bold", ha="center", color="#1a1a2e")
fig.text(0.755, 0.96,
         "(b)  LightAudioNet  —  Lightweight 3-Stream Audio Detector",
         fontsize=12, fontweight="bold", ha="center", color="#1a1a2e")

# ════════════════════════════════════════════════════════════════════════════
# LEFT PANEL — FakeFormer (Visual)
# ════════════════════════════════════════════════════════════════════════════
ax = fig.add_subplot(gs[0])
ax.set_xlim(0, 10); ax.set_ylim(0, 10.2)
ax.axis("off"); ax.set_facecolor(BG)
ax.axvline(x=9.9, color="#DDDDDD", lw=1.0, zorder=0)

# Input
box(ax, 5.0, 9.6,  8.0, 0.62, C_INPUT,
    "Input: T = 6 Face Crops  (224 × 224 × 3 RGB)", fs=9.0)

# Arrows to streams
arr(ax, 3.2, 9.29, 2.5, 8.77)
arr(ax, 6.8, 9.29, 7.5, 8.77)

# Spatial stream
box(ax, 2.5, 8.5,  4.2, 0.52, C_SPAT,
    "EfficientNet-B4\n(Spatial Stream)", fs=8.5)
arr(ax, 2.5, 8.24, 2.5, 7.72)
box(ax, 2.5, 7.45, 3.8, 0.52, C_SPAT,
    "Global Avg Pool  →  1792-dim", fs=8.5)
arr(ax, 2.5, 7.19, 2.5, 6.52)

# Frequency stream
box(ax, 7.5, 8.5,  4.2, 0.52, C_FREQ,
    "2D FFT Magnitude\n(Frequency Stream)", fs=8.5)
arr(ax, 7.5, 8.24, 7.5, 7.72)
box(ax, 7.5, 7.45, 3.8, 0.52, C_FREQ,
    "FreqCNN  (4-layer Conv2d)  →  512-dim", fs=8.5)
arr(ax, 7.5, 7.19, 7.5, 6.52)

# Stream labels
ax.text(2.5, 9.08, "Spatial Stream", ha="center", va="center",
        fontsize=8, color=C_SPAT, fontweight="bold")
ax.text(7.5, 9.08, "Frequency Stream", ha="center", va="center",
        fontsize=8, color=C_FREQ, fontweight="bold")

# Fusion
arr(ax, 3.6, 6.27, 4.3, 5.77)
arr(ax, 6.4, 6.27, 5.7, 5.77)
box(ax, 5.0, 5.5,  7.2, 0.52, C_FUSE,
    "Concat  [1792 + 512]  →  Linear + LayerNorm  →  512-dim", fs=8.5)
arr(ax, 5.0, 5.24, 5.0, 4.72)

# CLS + PE
box(ax, 5.0, 4.45, 7.2, 0.52, C_TRANS,
    "[CLS] Token  +  Sinusoidal Positional Encoding  →  Seq [T+1, 512]", fs=8.5)
arr(ax, 5.0, 4.19, 5.0, 3.67)

# Transformer
box(ax, 5.0, 3.4,  7.2, 0.52, C_TRANS,
    "Transformer Encoder  —  4 Layers × 4 Heads,  d_model = 512", fs=8.5)
arr(ax, 5.0, 3.14, 5.0, 2.62)

# CLS output
box(ax, 5.0, 2.35, 5.5, 0.52, C_TRANS,
    "CLS Token Output  (global sequence repr.)  512-dim", fs=8.5)
arr(ax, 5.0, 2.09, 5.0, 1.57)

# Classifier
box(ax, 5.0, 1.3,  4.5, 0.52, C_OUT,
    "FC Classifier  [512 → 256 → 2]", fs=9)
arr(ax, 5.0, 1.04, 5.0, 0.52)
box(ax, 5.0, 0.26, 2.8, 0.42, "#888888",
    "Real  /  Fake", fs=9.2)

# Dimension annotation
ax.text(5.0, 6.1, "per-frame features fused, then temporal modeling →",
        ha="center", va="center", fontsize=7.5, color="#777777", style="italic")

# ════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — LightAudioNet (Audio)
# ════════════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1])
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10.2)
ax2.axis("off"); ax2.set_facecolor(BG)

# Input
box(ax2, 5.0, 9.6, 6.5, 0.62, C_INPUT,
    "Input: Raw Audio Waveform  x[n]  (16 kHz,  ~4 sec)", fs=9.0)

# Arrows to 3 streams
arr(ax2, 2.5, 9.29, 1.5, 8.77)   # left  → Mel
arr(ax2, 5.0, 9.29, 5.0, 8.77)   # centre → LFCC
arr(ax2, 7.5, 9.29, 8.5, 8.77)   # right  → GD

# ── Mel stream ──────────────────────────────────────────────
box(ax2, 1.5, 8.5,  2.6, 0.52, C_MEL,
    "Log Mel\nSpectrogram\n(80 bins)", fs=8.2)
arr(ax2, 1.5, 8.24, 1.5, 7.72)
box(ax2, 1.5, 7.45, 2.6, 0.52, C_MEL,
    "StreamCNN\n(3×Conv2d\n+BN+Pool)", fs=8.2)
arr(ax2, 1.5, 7.19, 1.5, 6.57)
box(ax2, 1.5, 6.3,  2.6, 0.52, C_MEL,
    "AdaptiveAvg\nPool  →\n128-dim", fs=8.2)

# ── LFCC stream ─────────────────────────────────────────────
box(ax2, 5.0, 8.5,  2.6, 0.52, C_LFCC,
    "LFCC\n(40 coeffs)\nLinear filterbank", fs=8.2)
arr(ax2, 5.0, 8.24, 5.0, 7.72)
box(ax2, 5.0, 7.45, 2.6, 0.52, C_LFCC,
    "StreamCNN\n(3×Conv2d\n+BN+Pool)", fs=8.2)
arr(ax2, 5.0, 7.19, 5.0, 6.57)
box(ax2, 5.0, 6.3,  2.6, 0.52, C_LFCC,
    "AdaptiveAvg\nPool  →\n128-dim", fs=8.2)

# ── Group Delay stream ──────────────────────────────────────
box(ax2, 8.5, 8.5,  2.6, 0.52, C_GD,
    "Modified Group\nDelay\n(257 bins)", fs=8.2)
arr(ax2, 8.5, 8.24, 8.5, 7.72)
box(ax2, 8.5, 7.45, 2.6, 0.52, C_GD,
    "StreamCNN\n(3×Conv2d\n+BN+Pool)", fs=8.2)
arr(ax2, 8.5, 7.19, 8.5, 6.57)
box(ax2, 8.5, 6.3,  2.6, 0.52, C_GD,
    "AdaptiveAvg\nPool  →\n128-dim", fs=8.2)

# Stream labels above
ax2.text(1.5, 9.08, "Mel Stream", ha="center", va="center",
         fontsize=8, color=C_MEL, fontweight="bold")
ax2.text(5.0, 9.08, "LFCC Stream", ha="center", va="center",
         fontsize=8, color=C_LFCC, fontweight="bold")
ax2.text(8.5, 9.08, "Group Delay\nStream", ha="center", va="center",
         fontsize=7.5, color=C_GD, fontweight="bold")

# GD formula annotation
ax2.text(8.5, 5.72,
         r"$\mathrm{GD}(\omega,t)=\frac{\mathrm{Re}[\mathrm{STFT}(n{\cdot}x)\cdot\overline{\mathrm{STFT}(x)}]}{|\mathrm{STFT}(x)|^2+\varepsilon}$",
         ha="center", va="center", fontsize=7.5, color=C_GD,
         bbox=dict(boxstyle="round,pad=0.3", fc="#F3E8FF", ec=C_GD, alpha=0.85))

# Arrows to concat
arr(ax2, 1.5, 6.04, 3.0, 5.37)
arr(ax2, 5.0, 6.04, 5.0, 5.37)
arr(ax2, 8.5, 6.04, 7.0, 5.37)

# Concat
box(ax2, 5.0, 5.1,  7.5, 0.52, C_CONCAT,
    "Concatenate  [128 ⊕ 128 ⊕ 128]  →  384-dim", fs=8.8)
arr(ax2, 5.0, 4.84, 5.0, 4.32)

# FC classifier
box(ax2, 5.0, 4.05, 6.5, 0.52, C_OUT,
    "FC Classifier  [384 → 256 → 2]\n(ReLU + Dropout 0.3)", fs=8.5)
arr(ax2, 5.0, 3.79, 5.0, 3.27)

box(ax2, 5.0, 3.0,  4.5, 0.52, C_OUT,
    "Softmax  →  Real / Fake  Probability", fs=8.5)
arr(ax2, 5.0, 2.74, 5.0, 2.22)
box(ax2, 5.0, 1.96, 2.8, 0.42, "#888888",
    "Real  /  Fake", fs=9.2)

# Total params note
ax2.text(5.0, 1.3,
         "Total: 0.38 M parameters  |  No pretrained backbone  |  Trained from scratch",
         ha="center", va="center", fontsize=8.2, color="#444444",
         bbox=dict(boxstyle="round,pad=0.3", fc="#E8F5E9", ec="#2D6A4F", alpha=0.85))

# "All streams trained jointly" note
ax2.text(5.0, 5.62,
         "All 3 streams trained jointly end-to-end",
         ha="center", va="center", fontsize=7.5, color="#555555", style="italic")

# ── Global legend ────────────────────────────────────────────────────────────
legend_els = [
    mpatches.Patch(facecolor=C_INPUT, label="Input"),
    mpatches.Patch(facecolor=C_SPAT,  label="Spatial stream (EfficientNet-B4)"),
    mpatches.Patch(facecolor=C_FREQ,  label="Frequency stream (FFT + FreqCNN)"),
    mpatches.Patch(facecolor=C_FUSE,  label="Feature fusion / projection"),
    mpatches.Patch(facecolor=C_TRANS, label="Transformer encoder / CLS token"),
    mpatches.Patch(facecolor=C_MEL,   label="Mel stream"),
    mpatches.Patch(facecolor=C_LFCC,  label="LFCC stream"),
    mpatches.Patch(facecolor=C_GD,    label="Group Delay stream"),
    mpatches.Patch(facecolor=C_CONCAT,label="Feature concatenation"),
    mpatches.Patch(facecolor=C_OUT,   label="Output classifier"),
]
fig.legend(handles=legend_els, loc="lower center", ncol=5,
           fontsize=8.5, framealpha=0.95, edgecolor="#CCCCCC",
           bbox_to_anchor=(0.5, 0.0), handlelength=1.2)

out = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/figures/architecture_combined.png"
plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")
