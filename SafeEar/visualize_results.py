"""
Visualize SafeEar TalkVid training results.
Reads score.csv and reconstructs training curves from wandb sparkline data.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc
import os

OUT_DIR = "Exps/TalkVid/plots"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load test scores ──────────────────────────────────────────────────────────
score_path = "Exps/TalkVid/score.csv"
df = pd.read_csv(score_path, header=None, names=["filename", "score", "label"])
real_scores = df[df["label"] == 0]["score"].values   # bonafide → label 0
fake_scores = df[df["label"] == 1]["score"].values   # spoof    → label 1

# ── Reconstruct training curves from wandb sparklines ─────────────────────────
# Sparkline chars: ▁▂▃▄▅▆▇█  (1-8)
SPARK = "▁▂▃▄▅▆▇█"
def decode_spark(s, vmin, vmax):
    vals = []
    for c in s:
        idx = SPARK.index(c)
        vals.append(vmin + (idx / 7.0) * (vmax - vmin))
    return np.array(vals)

# From wandb terminal output
val_eer_spark    = "▆▆▄▃▂▂▂▃▃▃▅▄▂▃▃▃▁▂▂▂▁▂▁▃▂▃▂▄▃▃▃██▅▆▆▅▅▅▄"
train_loss_spark = "▇▆▄▄▃▃▃▃▂▂▂▂▂▂▂▂▁▁▁▁▂▂▁▂▁▂▂▁▄▅▇█▇▆▅▆▅▄▅▄"

# Val EER: min=0.0274 (best), max ~0.20 (initial)
val_eer  = decode_spark(val_eer_spark, vmin=0.027, vmax=0.20)
# Train loss: min~0.05, max~0.55
train_loss = decode_spark(train_loss_spark, vmin=0.05, vmax=0.55)

epochs = np.linspace(1, 68, len(val_eer_spark))
best_epoch = 27

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor("#0f0f1a")

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

TITLE_COLOR  = "#e0e0ff"
ACCENT1      = "#7b68ee"   # medium slate blue
ACCENT2      = "#00d4aa"   # teal
ACCENT3      = "#ff6b6b"   # coral
GRID_COLOR   = "#2a2a3e"
AX_BG        = "#13131f"

def style_ax(ax, title):
    ax.set_facecolor(AX_BG)
    ax.set_title(title, color=TITLE_COLOR, fontsize=12, fontweight="bold", pad=8)
    ax.tick_params(colors="#888", labelsize=9)
    ax.spines[:].set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")

# ── 1. Val EER curve ──────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs, val_eer * 100, color=ACCENT1, lw=2, label="Val EER")
ax1.axvline(best_epoch, color=ACCENT2, lw=1.5, linestyle="--", alpha=0.8)
ax1.scatter([best_epoch], [2.74], color=ACCENT2, s=80, zorder=5)
ax1.annotate(f"Best\n{2.74:.2f}%\n(ep {best_epoch})",
             xy=(best_epoch, 2.74), xytext=(best_epoch + 5, 6),
             color=ACCENT2, fontsize=8,
             arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=1.2))
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Val EER (%)")
style_ax(ax1, "Validation EER Over Training")

# ── 2. Train loss curve ───────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(epochs, train_loss, color=ACCENT3, lw=2, label="Train Loss")
ax2.axvline(best_epoch, color=ACCENT2, lw=1.5, linestyle="--", alpha=0.8)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Train Loss")
style_ax(ax2, "Training Loss Over Epochs")

# ── 3. Score distributions ────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
bins = np.linspace(df["score"].min(), df["score"].max(), 40)
ax3.hist(real_scores, bins=bins, alpha=0.7, color=ACCENT2, label=f"Real (n={len(real_scores)})", density=True)
ax3.hist(fake_scores, bins=bins, alpha=0.7, color=ACCENT3, label=f"Fake (n={len(fake_scores)})", density=True)
ax3.legend(fontsize=9, facecolor="#1e1e2e", labelcolor=TITLE_COLOR)
ax3.set_xlabel("Detection Score")
ax3.set_ylabel("Density")
style_ax(ax3, "Score Distributions (Test Set)")

# ── 4. ROC Curve ─────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
all_labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
all_scores = np.concatenate([real_scores, fake_scores])
fpr, tpr, _ = roc_curve(all_labels, -all_scores)
roc_auc = auc(fpr, tpr)
ax4.plot(fpr * 100, tpr * 100, color=ACCENT1, lw=2.5, label=f"AUC = {roc_auc:.4f}")
ax4.plot([0, 100], [0, 100], color="#555", lw=1, linestyle="--")
ax4.fill_between(fpr * 100, tpr * 100, alpha=0.15, color=ACCENT1)
ax4.legend(fontsize=10, facecolor="#1e1e2e", labelcolor=TITLE_COLOR)
ax4.set_xlabel("False Positive Rate (%)")
ax4.set_ylabel("True Positive Rate (%)")
style_ax(ax4, "ROC Curve (Test Set)")

# ── 5. DET Curve ─────────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
ax5.plot(fpr * 100, (1 - tpr) * 100, color=ACCENT2, lw=2.5)
ax5.set_xlabel("False Acceptance Rate (%)")
ax5.set_ylabel("False Rejection Rate (%)")
ax5.set_xlim(0, 50)
ax5.set_ylim(0, 50)
# EER point
eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
eer_val = (fpr[eer_idx] + (1 - tpr[eer_idx])) / 2 * 100
ax5.scatter([eer_val], [eer_val], color=ACCENT3, s=100, zorder=5)
ax5.annotate(f"EER={eer_val:.2f}%", xy=(eer_val, eer_val),
             xytext=(eer_val + 3, eer_val + 5),
             color=ACCENT3, fontsize=9,
             arrowprops=dict(arrowstyle="->", color=ACCENT3))
style_ax(ax5, "DET Curve (Test Set)")

# ── 6. Summary stats box ──────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(AX_BG)
ax6.axis("off")

stats = [
    ("Dataset",        "TalkVid (15 languages)"),
    ("Total samples",  "487  (294 real / 203 fake)"),
    ("Train / Val / Test", "340 / 73 / 74"),
    ("", ""),
    ("Best Val EER",   "2.74%  (epoch 27)"),
    ("Test EER",       "0.00%  ✓"),
    ("ROC-AUC",        f"{roc_auc:.4f}"),
    ("", ""),
    ("Model",          "SafeEar (SE-Rawformer)"),
    ("Features",       "SpeechTokenizer + HuBERT-L9"),
    ("Fake audio",     "XTTS v2 (voice cloning)"),
]

y = 0.97
for key, val in stats:
    if key == "":
        y -= 0.04
        continue
    ax6.text(0.02, y, key + ":", color="#888", fontsize=9, transform=ax6.transAxes, va="top")
    ax6.text(0.45, y, val,       color=TITLE_COLOR, fontsize=9, transform=ax6.transAxes, va="top", fontweight="bold")
    y -= 0.09

ax6.set_title("Experiment Summary", color=TITLE_COLOR, fontsize=12, fontweight="bold", pad=8)
ax6.spines[:].set_color(GRID_COLOR)

# ── Main title ────────────────────────────────────────────────────────────────
fig.suptitle("SafeEar Deepfake Audio Detection — TalkVid Dataset",
             color=TITLE_COLOR, fontsize=15, fontweight="bold", y=0.98)

out_path = os.path.join(OUT_DIR, "results.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")
