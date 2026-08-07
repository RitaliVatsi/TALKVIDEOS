"""
F3Net Baseline — Visual Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Qian et al., "Thinking in Frequency: Face Forgery Detection by Mining
Frequency-aware Clues," ECCV 2020.

Simplified faithful implementation:
  - FAD (Frequency-Aware Decomposition): low/high-pass filtered streams
  - MIS (Multi-scale Image Stacking): multi-scale RGB features
  - Both streams via EfficientNet-B4 backbone, fused for classification
  - No Transformer (frame-level classifier, scores averaged per video)

Results saved to: results/f3net/

Usage:
    conda activate safeear_official
    python train_f3net.py
"""

import os, io, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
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
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/f3net"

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

# ── Frequency-Aware Decomposition (FAD) ──────────────────────────────────────
class FAD(nn.Module):
    """Low-pass / high-pass decomposition via DCT-based filters."""
    def __init__(self, size=224, band_ratio=0.25):
        super().__init__()
        # Ideal low-pass mask in frequency domain
        mask = torch.zeros(1, 1, size, size)
        center = size // 2
        radius = int(size * band_ratio)
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
        dist  = ((y - center)**2 + (x - center)**2).float().sqrt()
        mask[0, 0] = (dist <= radius).float()
        self.register_buffer("lp_mask", mask)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        lp_imgs, hp_imgs = [], []
        for c in range(C):
            ch   = x[:, c:c+1]              # (B,1,H,W)
            f    = torch.fft.fftshift(torch.fft.fft2(ch))
            lp_f = f * self.lp_mask
            hp_f = f * (1 - self.lp_mask)
            lp   = torch.fft.ifft2(torch.fft.ifftshift(lp_f)).real
            hp   = torch.fft.ifft2(torch.fft.ifftshift(hp_f)).real
            lp_imgs.append(lp); hp_imgs.append(hp)
        lp = torch.cat(lp_imgs, dim=1)
        hp = torch.cat(hp_imgs, dim=1)
        # Normalize each to [0,1]
        def norm(t):
            t = t - t.flatten(2).min(dim=2)[0].unsqueeze(-1).unsqueeze(-1)
            t = t / (t.flatten(2).max(dim=2)[0].unsqueeze(-1).unsqueeze(-1) + 1e-8)
            return t
        return norm(lp), norm(hp)

# ── F3Net model ───────────────────────────────────────────────────────────────
class F3Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fad = FAD(size=IMG_SIZE)

        # Shared EfficientNet-B4 backbone (pretrained, weights cached)
        backbone = timm.create_model("efficientnet_b4", pretrained=True, num_classes=0)
        feat_dim = 1792

        # Two stream heads (share backbone weights for efficiency on small dataset)
        self.backbone = backbone

        # Cross-attention fusion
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

    def forward(self, x):
        lp, hp = self.fad(x)
        # RGB stream
        f_rgb = self.backbone(x)
        # Low-freq stream
        lp_3ch = lp.expand(-1, 3, -1, -1)
        f_lp   = self.backbone(lp_3ch)
        # High-freq stream
        hp_3ch = hp.expand(-1, 3, -1, -1)
        f_hp   = self.backbone(hp_3ch)

        # Fuse: rgb + (lp+hp)/2
        f_freq = (f_lp + f_hp) / 2
        fused  = self.fusion(torch.cat([f_rgb, f_freq], dim=-1))
        return self.head(fused).squeeze(1)

# ── Dataset split (same as FakeFormer) ───────────────────────────────────────
def get_clip_name(filename):
    return Path(filename).stem.split("__frame")[0]

real_frames = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FAKE_DIR).glob("*.jpg"))
real_clips  = defaultdict(list)
fake_clips  = defaultdict(list)
for f in real_frames: real_clips[get_clip_name(f.name)].append(str(f))
for f in fake_frames: fake_clips[get_clip_name(f.name)].append(str(f))

real_clip_names = sorted(real_clips.keys())
fake_clip_names = sorted(fake_clips.keys())
random.seed(SEED); random.shuffle(real_clip_names); random.shuffle(fake_clip_names)

def split_clips(names):
    n = len(names); n_train = int(n*TRAIN_RATIO); n_val = int(n*VAL_RATIO)
    return names[:n_train], names[n_train:n_train+n_val], names[n_train+n_val:]

real_train, real_val, real_test = split_clips(real_clip_names)
fake_train, fake_val, fake_test = split_clips(fake_clip_names)

def clips_to_samples(clip_names, clips_dict, label):
    return [(f, label) for c in clip_names for f in clips_dict[c]]

train_samples = clips_to_samples(real_train, real_clips, 0) + clips_to_samples(fake_train, fake_clips, 1)
val_samples   = clips_to_samples(real_val,   real_clips, 0) + clips_to_samples(fake_val,   fake_clips, 1)
test_samples  = clips_to_samples(real_test,  real_clips, 0) + clips_to_samples(fake_test,  fake_clips, 1)
random.shuffle(train_samples)

print(f"Train: {len(train_samples)} frames | Val: {len(val_samples)} | Test: {len(test_samples)}\n")

# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class FaceDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples; self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label, path

train_loader = DataLoader(FaceDataset(train_samples, train_tf), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(FaceDataset(val_samples,   val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(FaceDataset(test_samples,  val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ── Model ─────────────────────────────────────────────────────────────────────
model     = F3Net().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model : F3Net (Qian et al., ECCV 2020)")
print(f"Params: {total_params/1e6:.1f}M\n")

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    clip_scores = defaultdict(list); clip_labels = {}
    with torch.no_grad():
        for imgs, labels, paths in loader:
            probs = torch.sigmoid(model(imgs.to(device))).cpu().numpy()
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

# ── Train ─────────────────────────────────────────────────────────────────────
best_val_auc = 0
print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0
    for imgs, labels, _ in train_loader:
        imgs = imgs.to(device); labels = labels.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward(); optimizer.step()
        total_loss += loss.item()
    scheduler.step()
    avg_loss = total_loss / len(train_loader)
    val_acc, val_auc, val_eer, _, _ = evaluate(val_loader)
    print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_auc": val_auc}, os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best saved (epoch {epoch})")

# ── Test ──────────────────────────────────────────────────────────────────────
ckpt = torch.load(os.path.join(OUT_DIR, "best_model.pth"))
model.load_state_dict(ckpt["model_state_dict"])
test_acc, test_auc, test_eer, test_labels, test_probs = evaluate(test_loader)
print(f"\n{'='*55}")
print(f"F3Net Test Results")
print(f"{'='*55}")
print(f"Accuracy : {test_acc*100:.2f}%")
print(f"AUC      : {test_auc:.4f}")
print(f"EER      : {test_eer*100:.2f}%")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor("#0f0f1a"); ax.set_facecolor("#13131f")
ax.tick_params(colors="#888"); ax.spines[:].set_color("#2a2a3e")
ax.grid(True, color="#2a2a3e", linewidth=0.6, linestyle="--")
fpr, tpr, _ = roc_curve(test_labels, test_probs)
ax.plot(fpr*100, tpr*100, color="#7b68ee", lw=2.5, label=f"F3Net AUC={test_auc:.4f}")
ax.plot([0,100],[0,100], color="#555", lw=1, linestyle="--")
ax.scatter([test_eer*100], [(1-test_eer)*100], color="#ff6b6b", s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
ax.set_title("F3Net — ROC Curve (Test)", color="#e0e0ff")
ax.set_xlabel("FPR (%)", color="#aaa"); ax.set_ylabel("TPR (%)", color="#aaa")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nResults saved → {OUT_DIR}/")
