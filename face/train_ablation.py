"""
Ablation Study — FakeFormer Components
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Tests three ablated variants to prove each component contributes:

  Variant A: Spatial-only    — remove frequency stream
  Variant B: No-Transformer  — replace Transformer with mean pooling
  Variant C: Single-frame    — no temporal modeling (T=1)
  Full model: FakeFormer     — already trained, loaded from checkpoint

Results saved to: results/ablation/

Usage:
    conda activate safeear_official
    python train_ablation.py
"""

import os
import io
import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from collections import defaultdict
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
REAL_DIR        = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FAKE_DIR        = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
OUT_DIR         = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/ablation"
FAKEFORMER_CKPT = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/fakeformer/best_model.pth"

SEQ_LEN     = 6
BATCH_SIZE  = 4
ACCUM_STEPS = 4
EPOCHS      = 40
LR          = 1e-4
IMG_SIZE    = 224
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
SEED        = 42
D_MODEL     = 512
NHEAD       = 4
NUM_LAYERS  = 4
DROPOUT     = 0.3

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── JPEG augmentation ─────────────────────────────────────────────────────────
class RandomJPEGCompression:
    def __init__(self, quality_range=(50, 95)):
        self.quality_range = quality_range
    def __call__(self, img):
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()

# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    RandomJPEGCompression(quality_range=(50, 95)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Frequency map ─────────────────────────────────────────────────────────────
def rgb_to_freq_map(t):
    gray = 0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]
    fft  = torch.fft.fftshift(torch.fft.fft2(gray))
    mag  = torch.log1p(fft.abs())
    mag  = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.unsqueeze(0)

# ── Dataset helpers ───────────────────────────────────────────────────────────
def get_clip_name(filename):
    name = Path(filename).stem
    name = name.replace("real_", "").replace("fake_", "")
    return name.split("__frame")[0]

real_frames = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FAKE_DIR).glob("*.jpg"))

real_clips = defaultdict(list)
fake_clips = defaultdict(list)
for f in real_frames: real_clips[get_clip_name(f.name)].append(str(f))
for f in fake_frames: fake_clips[get_clip_name(f.name)].append(str(f))
for c in real_clips: real_clips[c].sort()
for c in fake_clips: fake_clips[c].sort()

real_clip_names = sorted(real_clips.keys())
fake_clip_names = sorted(fake_clips.keys())
random.seed(SEED)
random.shuffle(real_clip_names)
random.shuffle(fake_clip_names)

def split_clips(names):
    n = len(names)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    return names[:n_train], names[n_train:n_train+n_val], names[n_train+n_val:]

real_train, real_val, real_test = split_clips(real_clip_names)
fake_train, fake_val, fake_test = split_clips(fake_clip_names)

def clips_to_sequences(clips_dict, label, seq_len):
    seqs = []
    for clip, frames in clips_dict.items():
        if len(frames) < seq_len:
            frames = frames + [frames[-1]] * (seq_len - len(frames))
        for i in range(0, len(frames) - seq_len + 1, seq_len):
            seqs.append((frames[i:i+seq_len], label, clip))
    return seqs

train_seqs = (
    clips_to_sequences({c: real_clips[c] for c in real_train}, 0, SEQ_LEN) +
    clips_to_sequences({c: fake_clips[c] for c in fake_train}, 1, SEQ_LEN)
)
val_seqs = (
    clips_to_sequences({c: real_clips[c] for c in real_val}, 0, SEQ_LEN) +
    clips_to_sequences({c: fake_clips[c] for c in fake_val}, 1, SEQ_LEN)
)
test_seqs = (
    clips_to_sequences({c: real_clips[c] for c in real_test}, 0, SEQ_LEN) +
    clips_to_sequences({c: fake_clips[c] for c in fake_test}, 1, SEQ_LEN)
)
random.shuffle(train_seqs)

print(f"Video-level split: Train={len(train_seqs)} seqs | Val={len(val_seqs)} | Test={len(test_seqs)}\n")

# ── SequenceDataset ───────────────────────────────────────────────────────────
class SequenceDataset(Dataset):
    def __init__(self, seqs, transform):
        self.seqs      = seqs
        self.transform = transform

    def __len__(self): return len(self.seqs)

    def __getitem__(self, idx):
        frames, label, clip = self.seqs[idx]
        imgs = [self.transform(Image.open(f).convert("RGB")) for f in frames]
        spatial = torch.stack(imgs)                           # (T, 3, H, W)
        freq    = torch.stack([rgb_to_freq_map(img) for img in imgs])  # (T, 1, H, W)
        return spatial, freq, label, clip

def make_loaders(seq_len_override=None):
    s = seq_len_override or SEQ_LEN
    tr = clips_to_sequences({c: real_clips[c] for c in real_train}, 0, s) + \
         clips_to_sequences({c: fake_clips[c] for c in fake_train}, 1, s)
    va = clips_to_sequences({c: real_clips[c] for c in real_val},   0, s) + \
         clips_to_sequences({c: fake_clips[c] for c in fake_val},   1, s)
    te = clips_to_sequences({c: real_clips[c] for c in real_test},  0, s) + \
         clips_to_sequences({c: fake_clips[c] for c in fake_test},  1, s)
    random.shuffle(tr)
    trl = DataLoader(SequenceDataset(tr, train_tf), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val = DataLoader(SequenceDataset(va, val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    tel = DataLoader(SequenceDataset(te, val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    return trl, val, tel

# ── Shared building blocks ────────────────────────────────────────────────────
class FreqCNN(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x):
        return self.proj(self.net(x).flatten(1))

def make_spatial_cnn():
    import timm as _timm
    m = _timm.create_model("efficientnet_b4", pretrained=True, num_classes=0)
    return m, 1792

def sinusoidal_pe(seq_len, d_model, device):
    pe  = torch.zeros(seq_len, d_model, device=device)
    pos = torch.arange(seq_len, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)

# ── Variant A: Spatial-only (no frequency stream) ────────────────────────────
class SpatialOnlyModel(nn.Module):
    """Ablation: remove frequency stream — spatial + Transformer only."""
    def __init__(self, d_model=512, nhead=4, num_layers=4, dropout=0.3):
        super().__init__()
        self.spatial_cnn, spatial_dim = make_spatial_cnn()
        self.proj    = nn.Sequential(nn.Linear(spatial_dim, d_model), nn.LayerNorm(d_model))
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer    = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model*4,
                                                   dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head    = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(d_model//2, 1))

    def forward(self, spatial, freq):
        B, T, C, H, W = spatial.shape
        flat   = spatial.view(B*T, C, H, W)
        sp_feat = self.spatial_cnn(flat).view(B, T, -1)
        tokens  = self.proj(sp_feat)
        pe      = sinusoidal_pe(T, tokens.shape[-1], tokens.device)
        tokens  = tokens + pe
        cls     = self.cls_tok.expand(B, -1, -1)
        out     = self.transformer(torch.cat([cls, tokens], dim=1))
        return self.head(out[:, 0]).squeeze(1)

# ── Variant B: No-Transformer (mean pooling instead) ─────────────────────────
class NoTransformerModel(nn.Module):
    """Ablation: replace Transformer with mean-pooling over frame features."""
    def __init__(self, d_model=512, dropout=0.3, **kwargs):
        super().__init__()
        self.spatial_cnn, spatial_dim = make_spatial_cnn()
        self.freq_cnn = FreqCNN(out_dim=512)
        self.proj     = nn.Sequential(nn.Linear(spatial_dim + 512, d_model), nn.LayerNorm(d_model))
        self.head     = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                       nn.Dropout(dropout), nn.Linear(d_model//2, 1))

    def forward(self, spatial, freq):
        B, T, C, H, W  = spatial.shape
        _, T, Cf, Hf, Wf = freq.shape
        sp_feat  = self.spatial_cnn(spatial.view(B*T, C, H, W)).view(B, T, -1)
        fr_feat  = self.freq_cnn(freq.view(B*T, Cf, Hf, Wf)).view(B, T, -1)
        fused    = self.proj(torch.cat([sp_feat, fr_feat], dim=-1))
        pooled   = fused.mean(dim=1)
        return self.head(pooled).squeeze(1)

# ── Variant C: Single-frame (T=1, no temporal) ───────────────────────────────
class SingleFrameModel(nn.Module):
    """Ablation: single frame, dual-stream, no temporal modeling."""
    def __init__(self, d_model=512, dropout=0.3, **kwargs):
        super().__init__()
        self.spatial_cnn, spatial_dim = make_spatial_cnn()
        self.freq_cnn = FreqCNN(out_dim=512)
        self.head     = nn.Sequential(
            nn.Linear(spatial_dim + 512, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model//2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model//2, 1),
        )

    def forward(self, spatial, freq):
        B, T, C, H, W    = spatial.shape
        _, T, Cf, Hf, Wf = freq.shape
        mid   = T // 2
        sp    = self.spatial_cnn(spatial[:, mid])
        fr    = self.freq_cnn(freq[:, mid])
        return self.head(torch.cat([sp, fr], dim=-1)).squeeze(1)

# ── Training / Evaluation ─────────────────────────────────────────────────────
criterion = nn.BCEWithLogitsLoss()

def evaluate(model, loader):
    model.eval()
    clip_scores = defaultdict(list)
    clip_labels = {}
    with torch.no_grad():
        for spatial, freq, labels, clips in loader:
            logits = model(spatial.to(device), freq.to(device))
            probs  = torch.sigmoid(logits).cpu().numpy()
            for p, l, c in zip(probs, labels.numpy(), clips):
                clip_scores[c].append(float(p))
                clip_labels[c] = int(l)
    video_labels = np.array([clip_labels[c] for c in clip_scores])
    video_probs  = np.array([np.mean(clip_scores[c]) for c in clip_scores])
    preds = (video_probs > 0.5).astype(int)
    acc   = accuracy_score(video_labels, preds)
    auc   = roc_auc_score(video_labels, video_probs)
    fpr, tpr, _ = roc_curve(video_labels, video_probs)
    eer   = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, video_labels, video_probs

def train_variant(name, model, seq_len=SEQ_LEN):
    print(f"\n{'='*60}")
    print(f"Training variant: {name}  (seq_len={seq_len})")
    print(f"{'='*60}")
    out_dir = os.path.join(OUT_DIR, name.lower().replace(" ", "_").replace("-", "_"))
    os.makedirs(out_dir, exist_ok=True)

    model = model.to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    trl, val_loader, tel = make_loaders(seq_len_override=seq_len)

    best_auc = 0
    history  = {"train_loss": [], "val_auc": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        opt.zero_grad()
        for step, (spatial, freq, labels, _) in enumerate(trl):
            spatial = spatial.to(device)
            freq    = freq.to(device)
            labels  = labels.float().to(device)
            loss    = criterion(model(spatial, freq), labels) / ACCUM_STEPS
            loss.backward()
            if (step + 1) % ACCUM_STEPS == 0 or step == len(trl) - 1:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            total_loss += loss.item() * ACCUM_STEPS
        sched.step()

        avg_loss = total_loss / len(trl)
        val_acc, val_auc, val_eer, _, _ = evaluate(model, val_loader)
        history["train_loss"].append(avg_loss)
        history["val_auc"].append(val_auc)

        print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
              f"Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_auc": val_auc, "name": name}, os.path.join(out_dir, "best_model.pth"))
            print(f"           ↑ Best saved (epoch {epoch})")

    # Test
    ckpt = torch.load(os.path.join(out_dir, "best_model.pth"))
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_auc, test_eer, test_labels, test_probs = evaluate(model, tel)
    print(f"\n[{name}] Test Acc={test_acc*100:.2f}%  AUC={test_auc:.4f}  EER={test_eer*100:.2f}%")

    # Save loss curve
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#13131f")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#2a2a3e")
    ax.grid(True, color="#2a2a3e", linewidth=0.6, linestyle="--")
    ax.plot(range(1, EPOCHS+1), history["val_auc"], color="#7b68ee", lw=2, label="Val AUC")
    ax.axhline(test_auc, color="#00d4aa", lw=1.5, linestyle="--", label=f"Test AUC={test_auc:.4f}")
    ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
    ax.set_title(name, color="#e0e0ff")
    ax.set_xlabel("Epoch", color="#aaa")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "val_auc.png"), dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    return {"name": name, "acc": test_acc, "auc": test_auc, "eer": test_eer,
            "labels": test_labels, "probs": test_probs}

# ── Run all variants ───────────────────────────────────────────────────────────
results = []

# Variant A: Spatial-only
results.append(train_variant("Spatial-only", SpatialOnlyModel(D_MODEL, NHEAD, NUM_LAYERS, DROPOUT)))

# Variant B: No-Transformer (mean pooling)
results.append(train_variant("No-Transformer", NoTransformerModel(D_MODEL, dropout=DROPOUT)))

# Variant C: Single-frame (T=1)
results.append(train_variant("Single-frame", SingleFrameModel(D_MODEL, dropout=DROPOUT), seq_len=1))

# Full FakeFormer (load from existing checkpoint)
print(f"\n{'='*60}")
print("Loading full FakeFormer from checkpoint...")
print(f"{'='*60}")
import sys
sys.path.insert(0, str(Path(FAKEFORMER_CKPT).parent.parent.parent / "face"))
from train_fakeformer import FakeFormer, SequenceDataset as FFDataset, clips_to_sequences as ff_c2s

ckpt_ff = torch.load(FAKEFORMER_CKPT)
cfg_ff  = ckpt_ff["config"]
ff_model = FakeFormer(d_model=cfg_ff["d_model"], nhead=cfg_ff["nhead"],
                       num_layers=cfg_ff["num_layers"]).to(device)
ff_model.load_state_dict(ckpt_ff["model_state_dict"])
ff_model.eval()

_, _, tel_full = make_loaders()
ff_acc, ff_auc, ff_eer, ff_labels, ff_probs = evaluate(ff_model, tel_full)
print(f"[FakeFormer Full] Test Acc={ff_acc*100:.2f}%  AUC={ff_auc:.4f}  EER={ff_eer*100:.2f}%")
results.append({"name": "FakeFormer (Full)", "acc": ff_acc, "auc": ff_auc, "eer": ff_eer,
                "labels": ff_labels, "probs": ff_probs})

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("ABLATION STUDY RESULTS")
print("="*65)
print(f"{'Model':<30} {'Accuracy':>10} {'AUC':>8} {'EER':>8}")
print("-"*65)
for r in results:
    print(f"{r['name']:<30} {r['acc']*100:>9.2f}% {r['auc']:>8.4f} {r['eer']*100:>7.2f}%")

# ── Visualization ─────────────────────────────────────────────────────────────
COLORS = ["#ff6b6b", "#ffd700", "#00d4aa", "#7b68ee"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor("#0f0f1a")
for ax in axes:
    ax.set_facecolor("#13131f")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#2a2a3e")
    ax.grid(True, color="#2a2a3e", linewidth=0.6, linestyle="--")
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#e0e0ff")

# ROC curves
from sklearn.metrics import roc_curve as _roc
for r, col in zip(results, COLORS):
    fpr, tpr, _ = _roc(r["labels"], r["probs"])
    axes[0].plot(fpr*100, tpr*100, color=col, lw=2,
                 label=f"{r['name']} AUC={r['auc']:.4f}")
axes[0].plot([0,100],[0,100], color="#555", lw=1, linestyle="--")
axes[0].legend(fontsize=8, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[0].set_title("ROC Curves — Ablation Study")
axes[0].set_xlabel("FPR (%)")
axes[0].set_ylabel("TPR (%)")

# EER bar chart
names = [r["name"] for r in results]
eers  = [r["eer"]*100 for r in results]
bars  = axes[1].bar(names, eers, color=COLORS, alpha=0.85)
for bar, eer in zip(bars, eers):
    axes[1].text(bar.get_x() + bar.get_width()/2, eer + 0.05,
                 f"{eer:.2f}%", ha="center", va="bottom", fontsize=9, color="#e0e0ff")
axes[1].set_title("EER Comparison — Ablation")
axes[1].set_ylabel("EER (%)")
axes[1].tick_params(axis='x', colors="#aaa", labelrotation=10)

best_eer = min(eers)
best_auc = max(r["auc"] for r in results)
fig.suptitle(f"FakeFormer Ablation Study  |  Best EER={best_eer:.2f}%  AUC={best_auc:.4f}",
             color="#e0e0ff", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ablation_results.png"), dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nResults saved → {OUT_DIR}/")
