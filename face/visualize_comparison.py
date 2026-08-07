"""
Visualize real vs fake face comparisons with model predictions.
Shows: original image | fake image | model confidence scores

Usage:
    python visualize_comparison.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REAL_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
FAKE_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
MODEL_PATH = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/face_detector/best_model.pth"
OUT_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/face_detector"
NUM_PAIRS  = 8   # number of real/fake pairs to show

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(123)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model ────────────────────────────────────────────────────────────────
model = models.efficientnet_b4(pretrained=False)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()
    return prob  # prob → 1 means fake, 0 means real

# ── Pick random matched pairs ─────────────────────────────────────────────────
real_files = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_files = {f.name: f for f in Path(FAKE_DIR).glob("*.jpg")}

# Only pairs where both real and fake exist
matched = [(r, fake_files[r.name]) for r in real_files if r.name in fake_files]
random.shuffle(matched)
pairs = matched[:NUM_PAIRS]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(NUM_PAIRS, 2, figsize=(10, NUM_PAIRS * 3))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Real vs Fake Face Detection", color="#e0e0ff",
             fontsize=16, fontweight="bold", y=1.01)

for row, (real_path, fake_path) in enumerate(pairs):
    real_prob = predict(str(real_path))
    fake_prob = predict(str(fake_path))

    real_img = Image.open(real_path).convert("RGB")
    fake_img = Image.open(fake_path).convert("RGB")

    for col, (img, prob, true_label) in enumerate([
        (real_img, real_prob, "REAL"),
        (fake_img, fake_prob, "FAKE"),
    ]):
        ax = axes[row, col]
        ax.imshow(img)
        ax.axis("off")
        ax.set_facecolor("#0f0f1a")

        # Prediction label
        pred_label = "FAKE" if prob > 0.5 else "REAL"
        correct = (pred_label == true_label)

        # Border color: green = correct, red = wrong
        border_color = "#00d4aa" if correct else "#ff6b6b"
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        # Title with ground truth and prediction
        conf = prob if prob > 0.5 else 1 - prob
        status = "✓" if correct else "✗"
        title = f"{status} GT: {true_label}  |  Pred: {pred_label} ({conf*100:.1f}%)"
        ax.set_title(title, color=border_color, fontsize=9, fontweight="bold", pad=4)

        # Confidence bar at bottom
        bar_ax = ax.inset_axes([0, -0.08, 1, 0.06])
        bar_ax.set_xlim(0, 1)
        bar_ax.set_ylim(0, 1)
        bar_ax.axis("off")
        bar_ax.add_patch(patches.FancyBboxPatch(
            (0, 0), prob, 1, boxstyle="round,pad=0.02",
            facecolor="#ff6b6b", alpha=0.8
        ))
        bar_ax.add_patch(patches.FancyBboxPatch(
            (prob, 0), 1-prob, 1, boxstyle="round,pad=0.02",
            facecolor="#00d4aa", alpha=0.8
        ))
        bar_ax.text(0.02, 0.5, "FAKE", color="white", fontsize=7, va="center", fontweight="bold")
        bar_ax.text(0.98, 0.5, "REAL", color="white", fontsize=7, va="center", ha="right", fontweight="bold")
        bar_ax.axvline(prob, color="white", lw=1.5)

plt.tight_layout(h_pad=3)
out_path = os.path.join(OUT_DIR, "real_vs_fake_comparison.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")
