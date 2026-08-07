"""
Visualize SafeEar results from score.csv

Plots:
1. Score distribution (real vs fake)
2. ROC curve + AUC
3. DET curve
4. Confusion matrix

Run after test.py generates score.csv:
    python visualize.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from scipy.stats import norm
import csv
import os

SCORE_PATH = "Exps/TalkVid/score.csv"
OUT_DIR    = "Exps/TalkVid/plots"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load scores ────────────────────────────────────────────────────────────────
scores, labels = [], []
with open(SCORE_PATH) as f:
    for line in f:
        parts = line.strip().split(",")
        score = float(parts[1])
        label = int(float(parts[2]))
        scores.append(score)
        labels.append(label)

scores = np.array(scores)
labels = np.array(labels)

real_scores = scores[labels == 0]  # low score = real
fake_scores = scores[labels == 1]  # high score = fake

print(f"Loaded {len(scores)} samples: {len(real_scores)} real, {len(fake_scores)} fake")
print(f"Real score mean: {real_scores.mean():.3f}")
print(f"Fake score mean: {fake_scores.mean():.3f}")

# ── Compute EER ────────────────────────────────────────────────────────────────
# high score = fake → use scores directly for fake detection
fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
roc_auc = auc(fpr, tpr)
fnr = 1 - tpr
eer_idx = np.argmin(np.abs(fpr - fnr))
eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
print(f"EER:  {eer*100:.2f}%")
print(f"AUC:  {roc_auc:.4f}")

# ── Plot ───────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 5))
gs  = gridspec.GridSpec(1, 4, figure=fig)
fig.suptitle("SafeEar — TalkVid English Dataset", fontsize=14, fontweight="bold")

# 1. Score Distribution
ax1 = fig.add_subplot(gs[0])
ax1.hist(real_scores, bins=20, alpha=0.6, color="steelblue", label=f"Real (n={len(real_scores)})", density=True)
ax1.hist(fake_scores, bins=20, alpha=0.6, color="tomato",    label=f"Fake (n={len(fake_scores)})", density=True)
ax1.axvline(x=thresholds[eer_idx], color="red", linestyle="--", label=f"EER threshold={thresholds[eer_idx]:.2f}")
ax1.set_title("Score Distribution")
ax1.set_xlabel("Score (higher = more fake)")
ax1.set_ylabel("Density")
ax1.legend()
ax1.grid(alpha=0.3)

# 2. ROC Curve
ax2 = fig.add_subplot(gs[1])
ax2.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.4f}")
ax2.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ax2.scatter(fpr[eer_idx], tpr[eer_idx], color="red", zorder=5, label=f"EER = {eer*100:.2f}%")
ax2.set_title("ROC Curve")
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.legend()
ax2.grid(alpha=0.3)

# 3. DET Curve
ax3 = fig.add_subplot(gs[2])
ax3.plot(fpr * 100, fnr * 100, color="purple", lw=2)
ax3.scatter(fpr[eer_idx] * 100, fnr[eer_idx] * 100, color="red", zorder=5, label=f"EER = {eer*100:.2f}%")
ax3.set_title("DET Curve")
ax3.set_xlabel("False Acceptance Rate (%)")
ax3.set_ylabel("False Rejection Rate (%)")
ax3.legend()
ax3.grid(alpha=0.3)

# 4. Confusion Matrix
ax4 = fig.add_subplot(gs[3])
threshold = thresholds[eer_idx]
preds = (scores >= threshold).astype(int)  # >= threshold → fake
cm = confusion_matrix(labels, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
disp.plot(ax=ax4, colorbar=False, cmap="Blues")
ax4.set_title(f"Confusion Matrix\n(EER threshold={threshold:.3f})")

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "results.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to: {out_path}")
plt.show()
