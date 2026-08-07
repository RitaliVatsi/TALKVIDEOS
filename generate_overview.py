import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

C_VIDEO    = "#5B5EA6"
C_VISUAL   = "#2E86AB"
C_AUDIO    = "#E76F51"
C_SPATIAL  = "#457B9D"
C_FREQ     = "#E84855"
C_HUBERT   = "#264653"
C_MEL      = "#E9C46A"
C_TRANS    = "#F4A261"
C_FUSION   = "#2A9D8F"
C_REAL     = "#3BB273"
C_FAKE     = "#E63946"
C_ARROW    = "#444444"

def box(ax, cx, cy, w, h, color, label, fs=9, tc="white", lw=1.5, radius=0.06):
    patch = FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                           boxstyle=f"round,pad={radius}", linewidth=lw,
                           edgecolor="white", facecolor=color, zorder=3)
    ax.add_patch(patch)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold", zorder=4, multialignment="center")

def arr(ax, x1, y1, x2, y2, col=C_ARROW, lw=2.0, style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=col, lw=lw), zorder=5)

def dashed_arr(ax, x1, y1, x2, y2, col="#888888"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5,
                                linestyle="dashed"), zorder=5)

fig, ax = plt.subplots(figsize=(20, 9))
ax.set_xlim(0, 20); ax.set_ylim(0, 9)
ax.axis("off")
fig.patch.set_facecolor("#F7F7F7")
ax.set_facecolor("#F7F7F7")

fig.text(0.5, 0.97,
         "FakeFormer: System Overview — Multimodal Deepfake Detection Pipeline",
         fontsize=14, fontweight="bold", ha="center", color="#1A1A2E")

# ─── INPUT VIDEO ──────────────────────────────────────────────────────────────
box(ax, 1.8, 4.5, 2.6, 1.2, C_VIDEO,
    "🎬  Input\nTalking-Head Video\n(Multilingual)", fs=9)

# ─── SPLIT ────────────────────────────────────────────────────────────────────
# upper arrow → visual
arr(ax, 3.1, 5.1, 4.3, 6.5, col=C_VISUAL)
ax.text(3.5, 6.0, "Video\nFrames", fontsize=8, color=C_VISUAL,
        fontweight="bold", ha="center")

# lower arrow → audio
arr(ax, 3.1, 3.9, 4.3, 2.5, col=C_AUDIO)
ax.text(3.5, 3.0, "Audio\nWaveform", fontsize=8, color=C_AUDIO,
        fontweight="bold", ha="center")

# ─── VISUAL BRANCH ────────────────────────────────────────────────────────────
# background shading
vis_bg = FancyBboxPatch((4.2, 5.2), 9.8, 2.9,
                        boxstyle="round,pad=0.1", linewidth=2,
                        edgecolor=C_VISUAL, facecolor="#EAF4FB",
                        alpha=0.5, zorder=1)
ax.add_patch(vis_bg)
ax.text(9.1, 8.3, "FakeFormer  (Visual Detector)", fontsize=10,
        fontweight="bold", color=C_VISUAL, ha="center")

# Face crops
box(ax, 5.2, 6.65, 1.6, 0.75, C_SPATIAL, "Face Crops\n224×224×3", fs=8.5)
arr(ax, 6.0, 6.65, 6.8, 6.65, col=C_SPATIAL)

# two sub-streams
box(ax, 7.7, 7.3, 1.5, 0.6, C_SPATIAL, "EfficientNet-B4\n→ 1792-dim", fs=8)
box(ax, 7.7, 6.0, 1.5, 0.6, C_FREQ,    "FFT FreqCNN\n→ 512-dim", fs=8)

arr(ax, 6.8, 6.8, 7.0, 7.3, col=C_SPATIAL)
arr(ax, 6.8, 6.5, 7.0, 6.0, col=C_FREQ)

arr(ax, 8.45, 7.3, 8.8, 6.65, col=C_SPATIAL)
arr(ax, 8.45, 6.0, 8.8, 6.65, col=C_FREQ)

# Fusion
box(ax, 9.5, 6.65, 1.3, 0.6, C_FUSION, "Fusion\n→ 512-dim", fs=8)
arr(ax, 10.15, 6.65, 10.7, 6.65, col=C_FUSION)

# Transformer
box(ax, 11.5, 6.65, 1.5, 0.6, C_TRANS, "Transformer\n4L × 4H", fs=8)
arr(ax, 12.25, 6.65, 12.8, 6.65, col=C_TRANS)

# Visual score
box(ax, 13.5, 6.65, 1.3, 0.6, C_VISUAL, "Visual\nScore", fs=8.5)

# ─── AUDIO BRANCH ─────────────────────────────────────────────────────────────
aud_bg = FancyBboxPatch((4.2, 0.9), 9.8, 2.9,
                        boxstyle="round,pad=0.1", linewidth=2,
                        edgecolor=C_AUDIO, facecolor="#FEF0E7",
                        alpha=0.5, zorder=1)
ax.add_patch(aud_bg)
ax.text(9.1, 0.55, "FakeFormerAudio  (Audio Detector)", fontsize=10,
        fontweight="bold", color=C_AUDIO, ha="center")

# Waveform
box(ax, 5.2, 2.35, 1.6, 0.75, C_AUDIO, "Waveform\nx(t)", fs=8.5)
arr(ax, 6.0, 2.35, 6.8, 2.35, col=C_AUDIO)

# two sub-streams
box(ax, 7.7, 3.0,  1.5, 0.6, C_HUBERT, "HuBERT\n(Frozen)", fs=8)
box(ax, 7.7, 1.7,  1.5, 0.6, C_MEL,    "MelCNN\n(Trained)", fs=8, tc="#333333")

arr(ax, 6.8, 2.55, 7.0, 3.0,  col=C_HUBERT)
arr(ax, 6.8, 2.15, 7.0, 1.7,  col=C_MEL)

arr(ax, 8.45, 3.0, 8.8, 2.35, col=C_HUBERT)
arr(ax, 8.45, 1.7, 8.8, 2.35, col=C_MEL)

# Ensemble
box(ax, 9.5, 2.35, 1.4, 0.6, C_FUSION, "Ensemble\n0.5+0.5", fs=8)
arr(ax, 10.2, 2.35, 10.7, 2.35, col=C_FUSION)

# Transformer
box(ax, 11.5, 2.35, 1.5, 0.6, C_HUBERT, "Transformer\n2L × 8H", fs=8)
arr(ax, 12.25, 2.35, 12.8, 2.35, col=C_HUBERT)

# Audio score
box(ax, 13.5, 2.35, 1.3, 0.6, C_AUDIO, "Audio\nScore", fs=8.5)

# ─── FUSION ───────────────────────────────────────────────────────────────────
arr(ax, 14.15, 6.65, 15.5, 5.3, col="#555555", lw=2.2)
arr(ax, 14.15, 2.35, 15.5, 3.7, col="#555555", lw=2.2)

box(ax, 16.3, 4.5, 2.2, 1.3, C_FUSION,
    "Multimodal\nFusion\nα·visual + (1-α)·audio", fs=9)

arr(ax, 17.4, 4.5, 18.1, 4.5, col=C_FUSION, lw=2.5)

# ─── OUTPUT ───────────────────────────────────────────────────────────────────
box(ax, 18.9, 5.4, 1.7, 0.8, C_REAL, "✔  REAL", fs=11)
box(ax, 18.9, 3.6, 1.7, 0.8, C_FAKE, "✘  FAKE", fs=11)

ax.text(18.2, 5.2, "s < 0.5", fontsize=7.5, color=C_REAL, ha="left")
ax.text(18.2, 3.8, "s ≥ 0.5", fontsize=7.5, color=C_FAKE, ha="left")

arr(ax, 18.1, 4.8, 18.05, 5.4, col=C_REAL, lw=1.8)
arr(ax, 18.1, 4.2, 18.05, 3.6, col=C_FAKE, lw=1.8)

# ─── DATASET label ────────────────────────────────────────────────────────────
box(ax, 1.8, 1.3, 2.6, 0.8, "#6D6875",
    "TalkVid-Fake\n15 Languages", fs=8.5)
dashed_arr(ax, 1.8, 1.7, 1.8, 3.8, col="#6D6875")

# ─── LEGEND ───────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=C_SPATIAL, label="Spatial stream (EfficientNet-B4)"),
    mpatches.Patch(facecolor=C_FREQ,    label="Frequency stream (FFT+CNN)"),
    mpatches.Patch(facecolor=C_HUBERT,  label="HuBERT semantic stream (frozen)"),
    mpatches.Patch(facecolor=C_MEL,     label="Mel-spectrogram stream (trained)", edgecolor="#ccc"),
    mpatches.Patch(facecolor=C_FUSION,  label="Fusion / ensemble"),
    mpatches.Patch(facecolor=C_TRANS,   label="Transformer encoder"),
    mpatches.Patch(facecolor=C_REAL,    label="Real prediction"),
    mpatches.Patch(facecolor=C_FAKE,    label="Fake prediction"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=8,
           fontsize=8.5, framealpha=0.95, edgecolor="#CCCCCC",
           bbox_to_anchor=(0.5, 0.0), handlelength=1.2)

plt.savefig("system_overview.png", dpi=200, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Saved: system_overview.png")
