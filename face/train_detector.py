"""
Face Deepfake Detector — EfficientNet-B4
Real frames:  dataset/frames/       → label 0
Fake frames:  dataset/frames_anon/  → label 1

Usage:
    python train_detector.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
REAL_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
FAKE_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
OUT_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/face_detector"

BATCH_SIZE  = 16
EPOCHS      = 30
LR          = 1e-4
IMG_SIZE    = 224
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Dataset ───────────────────────────────────────────────────────────────────
class FaceDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Collect samples
real_files = [(str(f), 0) for f in sorted(Path(REAL_DIR).glob("*.jpg"))]
fake_files = [(str(f), 1) for f in sorted(Path(FAKE_DIR).glob("*.jpg"))]

# Match counts
min_count = min(len(real_files), len(fake_files))
real_files = real_files[:min_count]
fake_files = fake_files[:min_count]

all_samples = real_files + fake_files
random.shuffle(all_samples)

n = len(all_samples)
n_train = int(n * TRAIN_RATIO)
n_val   = int(n * VAL_RATIO)

train_set = FaceDataset(all_samples[:n_train], train_tf)
val_set   = FaceDataset(all_samples[n_train:n_train+n_val], val_tf)
test_set  = FaceDataset(all_samples[n_train+n_val:], val_tf)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

print(f"Total: {n} | Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")
print(f"  Real: {min_count} | Fake: {min_count}\n")

# ── Model ─────────────────────────────────────────────────────────────────────
model = models.efficientnet_b4(pretrained=True)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ── Training ──────────────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    preds = (all_probs > 0.5).astype(int)
    acc   = accuracy_score(all_labels, preds)
    auc   = roc_auc_score(all_labels, all_probs)
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, all_labels, all_probs

best_val_auc = 0
history = {"train_loss": [], "val_acc": [], "val_auc": [], "val_eer": []}

print("Starting training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs   = imgs.to(device)
        labels = labels.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs).squeeze(1), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()

    avg_loss = total_loss / len(train_loader)
    val_acc, val_auc, val_eer, _, _ = evaluate(val_loader)

    history["train_loss"].append(avg_loss)
    history["val_acc"].append(val_acc)
    history["val_auc"].append(val_auc)
    history["val_eer"].append(val_eer)

    print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best model saved (AUC={val_auc:.4f})")

# ── Test evaluation ───────────────────────────────────────────────────────────
print("\n--- Test Evaluation ---")
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pth")))
test_acc, test_auc, test_eer, test_labels, test_probs = evaluate(test_loader)
print(f"Test Accuracy : {test_acc*100:.2f}%")
print(f"Test AUC      : {test_auc:.4f}")
print(f"Test EER      : {test_eer*100:.2f}%")

# ── Visualize ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.patch.set_facecolor("#0f0f1a")
COLORS = ["#7b68ee", "#00d4aa", "#ff6b6b"]

for ax in axes:
    ax.set_facecolor("#13131f")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#2a2a3e")
    ax.grid(True, color="#2a2a3e", linewidth=0.6, linestyle="--")
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#e0e0ff")

epochs_x = range(1, EPOCHS + 1)

# Loss
axes[0].plot(epochs_x, history["train_loss"], color=COLORS[2], lw=2)
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")

# AUC
axes[1].plot(epochs_x, history["val_auc"], color=COLORS[0], lw=2)
axes[1].axhline(test_auc, color=COLORS[1], linestyle="--", lw=1.5, label=f"Test AUC={test_auc:.4f}")
axes[1].legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[1].set_title("Validation AUC")
axes[1].set_xlabel("Epoch")

# ROC
fpr, tpr, _ = roc_curve(test_labels, test_probs)
axes[2].plot(fpr*100, tpr*100, color=COLORS[0], lw=2.5, label=f"AUC={test_auc:.4f}")
axes[2].plot([0,100],[0,100], color="#555", lw=1, linestyle="--")
axes[2].fill_between(fpr*100, tpr*100, alpha=0.15, color=COLORS[0])
axes[2].scatter([test_eer*100], [(1-test_eer)*100], color=COLORS[2], s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
axes[2].legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[2].set_title("ROC Curve (Test)")
axes[2].set_xlabel("FPR (%)")
axes[2].set_ylabel("TPR (%)")

fig.suptitle("Face Deepfake Detector — EfficientNet-B4", color="#e0e0ff", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nResults saved to: {OUT_DIR}/results.png")
