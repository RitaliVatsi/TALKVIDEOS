"""
Video-level Face Deepfake Detector
- Groups frames by video clip
- Trains EfficientNet-B4 on frames
- At test time: averages frame scores per video → AI / NOT AI decision

Usage:
    python train_video_detector.py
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
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
REAL_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
FAKE_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
OUT_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/video_detector"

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

# ── Group frames by video clip ─────────────────────────────────────────────────
def get_clip_name(filename):
    return Path(filename).stem.split("__frame")[0]

real_frames = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FAKE_DIR).glob("*.jpg"))

# Group by clip
real_clips = defaultdict(list)
for f in real_frames:
    real_clips[get_clip_name(f.name)].append(str(f))

fake_clips = defaultdict(list)
for f in fake_frames:
    fake_clips[get_clip_name(f.name)].append(str(f))

# Video-level split (no leakage — same video never in both train and test)
real_clip_names = sorted(real_clips.keys())
fake_clip_names = sorted(fake_clips.keys())

random.shuffle(real_clip_names)
random.shuffle(fake_clip_names)

def split_clips(clip_names):
    n = len(clip_names)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    return (clip_names[:n_train],
            clip_names[n_train:n_train+n_val],
            clip_names[n_train+n_val:])

real_train, real_val, real_test = split_clips(real_clip_names)
fake_train, fake_val, fake_test = split_clips(fake_clip_names)

def clips_to_samples(clip_names, clips_dict, label):
    samples = []
    for clip in clip_names:
        for frame in clips_dict[clip]:
            samples.append((frame, label))
    return samples

train_samples = clips_to_samples(real_train, real_clips, 0) + clips_to_samples(fake_train, fake_clips, 1)
val_samples   = clips_to_samples(real_val,   real_clips, 0) + clips_to_samples(fake_val,   fake_clips, 1)
test_samples  = clips_to_samples(real_test,  real_clips, 0) + clips_to_samples(fake_test,  fake_clips, 1)

random.shuffle(train_samples)

print(f"Video-level split (no leakage):")
print(f"  Train: {len(real_train)} real clips + {len(fake_train)} fake clips = {len(train_samples)} frames")
print(f"  Val:   {len(real_val)} real clips + {len(fake_val)} fake clips = {len(val_samples)} frames")
print(f"  Test:  {len(real_test)} real clips + {len(fake_test)} fake clips = {len(test_samples)} frames\n")

# ── Dataset ───────────────────────────────────────────────────────────────────
class FaceDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label, path

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_loader = DataLoader(FaceDataset(train_samples, train_tf), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
val_loader   = DataLoader(FaceDataset(val_samples,   val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
test_loader  = DataLoader(FaceDataset(test_samples,  val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# ── Model ─────────────────────────────────────────────────────────────────────
model = models.efficientnet_b4(pretrained=True)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ── Evaluate at frame level ───────────────────────────────────────────────────
def evaluate_frame(loader):
    model.eval()
    all_labels, all_probs, all_paths = [], [], []
    with torch.no_grad():
        for imgs, labels, paths in loader:
            logits = model(imgs.to(device)).squeeze(1)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
            all_paths.extend(paths)
    return np.array(all_labels), np.array(all_probs), all_paths

# ── Evaluate at VIDEO level (aggregate frames per clip) ───────────────────────
def evaluate_video(loader):
    labels_arr, probs_arr, paths_arr = evaluate_frame(loader)

    # Group by clip
    clip_scores  = defaultdict(list)
    clip_labels  = {}
    for label, prob, path in zip(labels_arr, probs_arr, paths_arr):
        clip = get_clip_name(Path(path).name)
        clip_scores[clip].append(prob)
        clip_labels[clip] = int(label)

    video_labels = []
    video_probs  = []
    for clip, scores in clip_scores.items():
        video_labels.append(clip_labels[clip])
        video_probs.append(np.mean(scores))   # average across frames

    video_labels = np.array(video_labels)
    video_probs  = np.array(video_probs)
    preds = (video_probs > 0.5).astype(int)

    acc = accuracy_score(video_labels, preds)
    auc = roc_auc_score(video_labels, video_probs)
    fpr, tpr, _ = roc_curve(video_labels, video_probs)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, video_labels, video_probs

# ── Training loop ─────────────────────────────────────────────────────────────
best_val_auc = 0
history = {"train_loss": [], "val_acc": [], "val_auc": [], "val_eer": []}

print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for imgs, labels, _ in train_loader:
        imgs   = imgs.to(device)
        labels = labels.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs).squeeze(1), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()

    avg_loss = total_loss / len(train_loader)
    val_acc, val_auc, val_eer, _, _ = evaluate_video(val_loader)

    history["train_loss"].append(avg_loss)
    history["val_acc"].append(val_acc)
    history["val_auc"].append(val_auc)
    history["val_eer"].append(val_eer)

    print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
          f"Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best model saved")

# ── Test evaluation ───────────────────────────────────────────────────────────
print("\n" + "="*50)
print("VIDEO-LEVEL TEST EVALUATION")
print("="*50)
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pth")))
test_acc, test_auc, test_eer, test_labels, test_probs = evaluate_video(test_loader)
print(f"Test Accuracy : {test_acc*100:.2f}%")
print(f"Test AUC      : {test_auc:.4f}")
print(f"Test EER      : {test_eer*100:.2f}%")

# Show per-video predictions
_, _, test_paths = evaluate_frame(test_loader)
clip_scores = defaultdict(list)
clip_labels_map = {}
for label, prob, path in zip(*[evaluate_frame(test_loader)[i] for i in range(3)]):
    clip = get_clip_name(Path(path).name)
    clip_scores[clip].append(prob)
    clip_labels_map[clip] = int(label)

print(f"\nPer-video decisions (test set):")
print(f"{'Clip':<50} {'GT':>6} {'Score':>7} {'Decision':>10}")
print("-" * 75)
correct = 0
for clip in sorted(clip_scores.keys())[:20]:
    score = np.mean(clip_scores[clip])
    gt    = "REAL" if clip_labels_map[clip] == 0 else "AI"
    pred  = "AI" if score > 0.5 else "REAL"
    mark  = "✓" if gt == pred else "✗"
    print(f"{mark} {clip[:48]:<48} {gt:>6} {score:>7.3f} {pred:>10}")
    if gt == pred: correct += 1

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

axes[0].plot(epochs_x, history["train_loss"], color=COLORS[2], lw=2)
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")

axes[1].plot(epochs_x, history["val_auc"], color=COLORS[0], lw=2, label="Val AUC")
axes[1].axhline(test_auc, color=COLORS[1], linestyle="--", lw=1.5, label=f"Test AUC={test_auc:.4f}")
axes[1].legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[1].set_title("Validation AUC (Video-level)")
axes[1].set_xlabel("Epoch")

fpr, tpr, _ = roc_curve(test_labels, test_probs)
axes[2].plot(fpr*100, tpr*100, color=COLORS[0], lw=2.5, label=f"AUC={test_auc:.4f}")
axes[2].plot([0,100],[0,100], color="#555", lw=1, linestyle="--")
axes[2].fill_between(fpr*100, tpr*100, alpha=0.15, color=COLORS[0])
axes[2].scatter([test_eer*100], [(1-test_eer)*100], color=COLORS[2], s=80, zorder=5,
                label=f"EER={test_eer*100:.2f}%")
axes[2].legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[2].set_title("ROC Curve — Video Level (Test)")
axes[2].set_xlabel("FPR (%)")
axes[2].set_ylabel("TPR (%)")

fig.suptitle("Video Deepfake Detector — EfficientNet-B4 (Video-level)",
             color="#e0e0ff", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"\nResults saved → {OUT_DIR}/results.png")
