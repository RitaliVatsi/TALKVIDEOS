"""
Generate Final Comparison Charts for Paper
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Produces:
  - results/comparison/visual_comparison.png
  - results/comparison/audio_comparison.png
  - results/comparison/combined_comparison.png

Usage:
    conda activate safeear_official
    python generate_comparison_charts.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUT_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/comparison"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Visual Results ─────────────────────────────────────────────────────────────
visual_models = [
    "Xception\n(ICCV'19)",
    "F3Net\n(ECCV'20)",
    "ViT-B/16\n(2022)",
    "SPSL\n(CVPR'21)",
    "BiLSTM\nTemporal",
    "FakeFormer\n(Ours)",
]
visual_acc = [82.28, 89.87, 88.61, 89.87, 93.67, 96.20]
visual_auc = [0.9779, 0.9701, 0.9734, 1.0000, 0.9838, 0.9929]
visual_eer = [4.55,  11.36,  5.71,  0.00,  5.71,  2.86]

# ── Audio Results ──────────────────────────────────────────────────────────────
audio_models = [
    "LCNN\n(classic)",
    "RawNet2\n(2021)",
    "AASIST\n(ICASSP'22)",
    "SafeEar\n(CCS'24)",
    "FakeFormerAudio\n(Ours)",
]
audio_acc = [90.91, 71.21, 71.21, 98.65, 93.24]
audio_auc = [0.9880, 0.8546, 0.7898, 1.0000, 0.9955]
audio_eer = [6.67,  27.78, 30.56,  0.00,  3.23]

# ── Colors ─────────────────────────────────────────────────────────────────────
BASELINE_COLOR = "#5a5a8a"
OUR_COLOR      = "#00d4aa"
BG_COLOR       = "#0f0f1a"
AX_COLOR       = "#13131f"
GRID_COLOR     = "#2a2a3e"
TEXT_COLOR     = "#e0e0ff"
LABEL_COLOR    = "#aaaaaa"

def style_ax(ax):
    ax.set_facecolor(AX_COLOR)
    ax.tick_params(colors=LABEL_COLOR, labelsize=9)
    ax.spines[:].set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle="--", axis='y')
    ax.xaxis.label.set_color(LABEL_COLOR)
    ax.yaxis.label.set_color(LABEL_COLOR)
    ax.title.set_color(TEXT_COLOR)

def bar_colors(models, our_color=OUR_COLOR, base_color=BASELINE_COLOR):
    return [our_color if "Ours" in m else base_color for m in models]

# ══════════════════════════════════════════════════════════════════════════════
# Figure 1: Visual Comparison (3 metrics)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor(BG_COLOR)

x     = np.arange(len(visual_models))
cols  = bar_colors(visual_models)
width = 0.6

# Accuracy
axes[0].bar(x, visual_acc, width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(visual_acc):
    axes[0].text(i, v + 0.3, f"{v:.1f}%", ha='center', va='bottom', fontsize=8, color=TEXT_COLOR, fontweight='bold' if "Ours" in visual_models[i] else 'normal')
axes[0].set_xticks(x); axes[0].set_xticklabels(visual_models, fontsize=8)
axes[0].set_ylabel("Accuracy (%)", color=LABEL_COLOR)
axes[0].set_ylim(70, 102)
axes[0].set_title("Accuracy ↑", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[0])

# AUC
axes[1].bar(x, [a*100 for a in visual_auc], width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(visual_auc):
    axes[1].text(i, v*100 + 0.3, f"{v:.4f}", ha='center', va='bottom', fontsize=7.5, color=TEXT_COLOR, fontweight='bold' if "Ours" in visual_models[i] else 'normal')
axes[1].set_xticks(x); axes[1].set_xticklabels(visual_models, fontsize=8)
axes[1].set_ylabel("AUC × 100", color=LABEL_COLOR)
axes[1].set_ylim(93, 103)
axes[1].set_title("AUC ↑", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[1])

# EER (lower is better)
axes[2].bar(x, visual_eer, width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(visual_eer):
    axes[2].text(i, v + 0.1, f"{v:.2f}%", ha='center', va='bottom', fontsize=8, color=TEXT_COLOR, fontweight='bold' if "Ours" in visual_models[i] else 'normal')
axes[2].set_xticks(x); axes[2].set_xticklabels(visual_models, fontsize=8)
axes[2].set_ylabel("EER (%) ↓", color=LABEL_COLOR)
axes[2].set_title("EER ↓ (lower is better)", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[2])

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=BASELINE_COLOR, label='Baseline'), Patch(facecolor=OUR_COLOR, label='Ours')]
fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=10,
           facecolor="#1e1e2e", labelcolor=TEXT_COLOR, bbox_to_anchor=(0.5, 1.02))

fig.suptitle("Visual Deepfake Detection — TalkVid-Fake Dataset",
             color=TEXT_COLOR, fontsize=13, fontweight='bold', y=1.06)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "visual_comparison.png"), dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: visual_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 2: Audio Comparison (3 metrics)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.patch.set_facecolor(BG_COLOR)

x    = np.arange(len(audio_models))
cols = bar_colors(audio_models)

# Accuracy
axes[0].bar(x, audio_acc, width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(audio_acc):
    axes[0].text(i, v + 0.3, f"{v:.1f}%", ha='center', va='bottom', fontsize=8, color=TEXT_COLOR, fontweight='bold' if "Ours" in audio_models[i] else 'normal')
axes[0].set_xticks(x); axes[0].set_xticklabels(audio_models, fontsize=8)
axes[0].set_ylabel("Accuracy (%)", color=LABEL_COLOR)
axes[0].set_ylim(60, 105)
axes[0].set_title("Accuracy ↑", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[0])

# AUC
axes[1].bar(x, [a*100 for a in audio_auc], width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(audio_auc):
    axes[1].text(i, v*100 + 0.3, f"{v:.4f}", ha='center', va='bottom', fontsize=7.5, color=TEXT_COLOR, fontweight='bold' if "Ours" in audio_models[i] else 'normal')
axes[1].set_xticks(x); axes[1].set_xticklabels(audio_models, fontsize=8)
axes[1].set_ylabel("AUC × 100", color=LABEL_COLOR)
axes[1].set_ylim(70, 103)
axes[1].set_title("AUC ↑", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[1])

# EER
axes[2].bar(x, audio_eer, width, color=cols, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(audio_eer):
    axes[2].text(i, v + 0.3, f"{v:.2f}%", ha='center', va='bottom', fontsize=8, color=TEXT_COLOR, fontweight='bold' if "Ours" in audio_models[i] else 'normal')
axes[2].set_xticks(x); axes[2].set_xticklabels(audio_models, fontsize=8)
axes[2].set_ylabel("EER (%) ↓", color=LABEL_COLOR)
axes[2].set_title("EER ↓ (lower is better)", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(axes[2])

fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=10,
           facecolor="#1e1e2e", labelcolor=TEXT_COLOR, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Audio Deepfake Detection — TalkVid-Fake Dataset",
             color=TEXT_COLOR, fontsize=13, fontweight='bold', y=1.06)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "audio_comparison.png"), dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: audio_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 3: Combined EER comparison (both modalities side by side)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(BG_COLOR)

# Visual EER
ax = axes[0]
xv   = np.arange(len(visual_models))
cols_v = bar_colors(visual_models)
bars = ax.bar(xv, visual_eer, width, color=cols_v, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(visual_eer):
    ax.text(i, v + 0.1, f"{v:.2f}%", ha='center', va='bottom', fontsize=8.5,
            color=TEXT_COLOR, fontweight='bold' if "Ours" in visual_models[i] else 'normal')
ax.set_xticks(xv); ax.set_xticklabels(visual_models, fontsize=8.5)
ax.set_ylabel("EER (%) ↓", color=LABEL_COLOR, fontsize=11)
ax.set_title("Visual Deepfake Detection — EER ↓", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(ax)

# Audio EER
ax = axes[1]
xa   = np.arange(len(audio_models))
cols_a = bar_colors(audio_models)
ax.bar(xa, audio_eer, width, color=cols_a, alpha=0.9, edgecolor="#333355", linewidth=0.8)
for i, v in enumerate(audio_eer):
    ax.text(i, v + 0.3, f"{v:.2f}%", ha='center', va='bottom', fontsize=8.5,
            color=TEXT_COLOR, fontweight='bold' if "Ours" in audio_models[i] else 'normal')
ax.set_xticks(xa); ax.set_xticklabels(audio_models, fontsize=8.5)
ax.set_ylabel("EER (%) ↓", color=LABEL_COLOR, fontsize=11)
ax.set_title("Audio Deepfake Detection — EER ↓", color=TEXT_COLOR, fontsize=11, fontweight='bold')
style_ax(ax)

fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=10,
           facecolor="#1e1e2e", labelcolor=TEXT_COLOR, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("FakeFormer vs Baselines — TalkVid-Fake (15 Languages)",
             color=TEXT_COLOR, fontsize=13, fontweight='bold', y=1.06)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "combined_comparison.png"), dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: combined_comparison.png")
print(f"\nAll charts saved → {OUT_DIR}/")
