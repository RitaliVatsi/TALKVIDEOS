"""
SPSL Baseline — Visual Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Liu et al., "Spatial-Phase Shallow Learning: Rethinking Face Forgery
Detection in Frequency Domain," CVPR 2021.

Key idea: phase spectrum of FFT captures blending discontinuities better
than magnitude. Combines phase map with RGB via dual-stream CNN.

Results saved to: results/spsl/

Usage:
    conda activate safeear_official
    python train_spsl.py
"""

import os, random, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from collections import defaultdict
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
REAL_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FAKE_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/spsl"

BATCH_SIZE  = 16
EPOCHS      = 40
LR          = 1e-4
IMG_SIZE    = 224
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Phase spectrum extraction ─────────────────────────────────────────────────
def rgb_to_phase_map(t):
    """Extract phase spectrum from grayscale image tensor (C,H,W) → (1,H,W)."""
    gray  = 0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]
    fft   = torch.fft.fftshift(torch.fft.fft2(gray))
    phase = torch.angle(fft)                     # [-π, π]
    phase = (phase + np.pi) / (2 * np.pi)        # normalize to [0, 1]
    return phase.unsqueeze(0)

# ── SPSL Model ────────────────────────────────────────────────────────────────
class SPSLNet(nn.Module):
    """
    Dual-stream: RGB spatial stream + phase spectrum stream.
    Both use EfficientNet-B4. Features fused via concat + FC.
    """
    def __init__(self):
        super().__init__()
        # RGB stream (pretrained, weights cached)
        self.rgb_stream   = timm.create_model("efficientnet_b4", pretrained=True,  num_classes=0)
        # Phase stream (1-channel → expand to 3ch, pretrained)
        self.phase_stream = timm.create_model("efficientnet_b4", pretrained=True,  num_classes=0)
        feat_dim = 1792

        self.fusion = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim // 2, 1),
        )

    def forward(self, rgb, phase):
        f_rgb   = self.rgb_stream(rgb)
        # Phase is 1-channel — tile to 3 channels
        phase3  = phase.expand(-1, 3, -1, -1)
        f_phase = self.phase_stream(phase3)
        fused   = self.fusion(torch.cat([f_rgb, f_phase], dim=-1))
        return self.head(fused).squeeze(1)

# ── Dataset ───────────────────────────────────────────────────────────────────
def get_clip_name(filename):
    return Path(filename).stem.split("__frame")[0]

real_frames = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FAKE_DIR).glob("*.jpg"))
real_clips  = defaultdict(list); fake_clips = defaultdict(list)
for f in real_frames: real_clips[get_clip_name(f.name)].append(str(f))
for f in fake_frames: fake_clips[get_clip_name(f.name)].append(str(f))

real_clip_names = sorted(real_clips.keys()); fake_clip_names = sorted(fake_clips.keys())
random.seed(SEED); random.shuffle(real_clip_names); random.shuffle(fake_clip_names)

def split_clips(names):
    n = len(names); nt = int(n*TRAIN_RATIO); nv = int(n*VAL_RATIO)
    return names[:nt], names[nt:nt+nv], names[nt+nv:]

real_train, real_val, real_test = split_clips(real_clip_names)
fake_train, fake_val, fake_test = split_clips(fake_clip_names)

def clips_to_samples(clip_names, clips_dict, label):
    return [(f, label) for c in clip_names for f in clips_dict[c]]

train_samples = clips_to_samples(real_train, real_clips, 0) + clips_to_samples(fake_train, fake_clips, 1)
val_samples   = clips_to_samples(real_val,   real_clips, 0) + clips_to_samples(fake_val,   fake_clips, 1)
test_samples  = clips_to_samples(real_test,  real_clips, 0) + clips_to_samples(fake_test,  fake_clips, 1)
random.shuffle(train_samples)
print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}\n")

base_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
aug_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class SPSLDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples; self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img  = Image.open(path).convert("RGB")
        t    = self.transform(img)
        phase = rgb_to_phase_map(t)
        return t, phase, label, path

train_loader = DataLoader(SPSLDataset(train_samples, aug_tf),  batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(SPSLDataset(val_samples,   base_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(SPSLDataset(test_samples,  base_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ── Training ──────────────────────────────────────────────────────────────────
model     = SPSLNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model : SPSL (Liu et al., CVPR 2021)")
print(f"Params: {total_params/1e6:.1f}M\n")

def evaluate(loader):
    model.eval()
    clip_scores = defaultdict(list); clip_labels = {}
    with torch.no_grad():
        for rgb, phase, labels, paths in loader:
            probs = torch.sigmoid(model(rgb.to(device), phase.to(device))).cpu().numpy()
            for p, l, path in zip(probs, labels.numpy(), paths):
                clip = get_clip_name(Path(path).name)
                clip_scores[clip].append(float(p)); clip_labels[clip] = int(l)
    vl = np.array([clip_labels[c] for c in clip_scores])
    vp = np.array([np.mean(clip_scores[c]) for c in clip_scores])
    acc = accuracy_score(vl, (vp > 0.5).astype(int))
    auc = roc_auc_score(vl, vp)
    fpr, tpr, _ = roc_curve(vl, vp)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, vl, vp

best_val_auc = 0
print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0
    for rgb, phase, labels, _ in train_loader:
        rgb = rgb.to(device); phase = phase.to(device); labels = labels.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(rgb, phase), labels)
        loss.backward(); optimizer.step()
        total_loss += loss.item()
    scheduler.step()
    val_acc, val_auc, val_eer, _, _ = evaluate(val_loader)
    print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_auc": val_auc}, os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best saved (epoch {epoch})")

ckpt = torch.load(os.path.join(OUT_DIR, "best_model.pth"))
model.load_state_dict(ckpt["model_state_dict"])
test_acc, test_auc, test_eer, test_labels, test_probs = evaluate(test_loader)
print(f"\n{'='*50}\nSPSL Test:  Acc={test_acc*100:.2f}%  AUC={test_auc:.4f}  EER={test_eer*100:.2f}%\n{'='*50}")

fpr, tpr, _ = roc_curve(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6,5)); fig.patch.set_facecolor("#0f0f1a"); ax.set_facecolor("#13131f")
ax.tick_params(colors="#888"); ax.spines[:].set_color("#2a2a3e"); ax.grid(True, color="#2a2a3e", lw=0.6, ls="--")
ax.plot(fpr*100, tpr*100, color="#7b68ee", lw=2.5, label=f"SPSL AUC={test_auc:.4f}")
ax.plot([0,100],[0,100], color="#555", lw=1, ls="--")
ax.scatter([test_eer*100],[(1-test_eer)*100], color="#ff6b6b", s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff"); ax.set_title("SPSL — ROC Curve (Test)", color="#e0e0ff")
ax.set_xlabel("FPR (%)", color="#aaa"); ax.set_ylabel("TPR (%)", color="#aaa")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close()
print(f"Results saved → {OUT_DIR}/")
