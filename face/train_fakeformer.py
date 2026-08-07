"""
FakeFormer: Frequency-Spatial Transformer Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Proposed Architecture:
  1. Dual-stream per-frame feature extraction:
       - Spatial stream  : EfficientNet-B4 on RGB face crop → 1792-dim
       - Frequency stream: 2D FFT magnitude map → lightweight CNN → 512-dim
  2. Feature fusion: concat spatial + frequency → linear projection → 512-dim
  3. Transformer encoder (4 heads, 4 layers) with positional encoding
       → models temporal inconsistencies across frame sequence
  4. [CLS] token classification head → Real / Fake

Key insight:
  - Face swaps leave GAN/blending artifacts in HIGH-FREQUENCY components
    that are invisible to the eye but captured by FFT magnitude spectrum
  - Transformer self-attention finds WHICH frames and WHICH feature dimensions
    are most suspicious — more expressive than LSTM

Results saved to: results/fakeformer/

Usage:
    conda activate safeear_official
    python train_fakeformer.py
"""

import os
import io
import math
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
REAL_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FAKE_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/fakeformer"

SEQ_LEN       = 6       # consecutive frames per sequence
BATCH_SIZE    = 4       # sequences per batch
ACCUM_STEPS   = 4       # effective batch = 16
EPOCHS        = 40
LR            = 1e-4
IMG_SIZE      = 224
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
SEED          = 42
D_MODEL       = 512     # transformer hidden dim
NHEAD         = 4       # attention heads
NUM_LAYERS    = 4       # transformer encoder layers
DROPOUT       = 0.3

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── JPEG compression augmentation ─────────────────────────────────────────────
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

# ── Frequency map transform (applied on tensor) ───────────────────────────────
def rgb_to_freq_map(x):
    """
    Convert RGB tensor (3, H, W) → frequency magnitude map (1, H, W).
    Steps:
      1. Convert to grayscale
      2. 2D FFT
      3. Shift zero-frequency to center
      4. Log magnitude (captures GAN fingerprints in high-freq region)
      5. Normalize to [0, 1]
    """
    # Grayscale: weighted average of RGB channels
    gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]  # (H, W)
    fft  = torch.fft.fft2(gray)
    fft  = torch.fft.fftshift(fft)
    mag  = torch.log1p(torch.abs(fft))  # log magnitude
    # Normalize to [0, 1]
    mag  = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.unsqueeze(0)  # (1, H, W)

# ── Group frames by clip ───────────────────────────────────────────────────────
def get_clip_name(filename):
    return Path(filename).stem.split("__frame")[0]

real_frames = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FAKE_DIR).glob("*.jpg"))

real_clips = defaultdict(list)
for f in real_frames:
    real_clips[get_clip_name(f.name)].append(str(f))

fake_clips = defaultdict(list)
for f in fake_frames:
    fake_clips[get_clip_name(f.name)].append(str(f))

for c in real_clips: real_clips[c].sort()
for c in fake_clips: fake_clips[c].sort()

# ── Build sequences ───────────────────────────────────────────────────────────
def clips_to_sequences(clips_dict, label, seq_len=SEQ_LEN):
    sequences = []
    for clip_name, frames in clips_dict.items():
        if len(frames) < seq_len:
            padded = frames + [frames[-1]] * (seq_len - len(frames))
            sequences.append((padded, label, clip_name))
        else:
            step = max(1, seq_len // 2)
            for start in range(0, len(frames) - seq_len + 1, step):
                sequences.append((frames[start:start + seq_len], label, clip_name))
    return sequences

# ── Video-level split ─────────────────────────────────────────────────────────
real_clip_names = sorted(real_clips.keys())
fake_clip_names = sorted(fake_clips.keys())
random.shuffle(real_clip_names)
random.shuffle(fake_clip_names)

def split_clips(names):
    n = len(names)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    return names[:n_train], names[n_train:n_train+n_val], names[n_train+n_val:]

real_train_c, real_val_c, real_test_c = split_clips(real_clip_names)
fake_train_c, fake_val_c, fake_test_c = split_clips(fake_clip_names)

def subset(clip_names, clips_dict):
    return {c: clips_dict[c] for c in clip_names if c in clips_dict}

train_seqs = (clips_to_sequences(subset(real_train_c, real_clips), 0) +
              clips_to_sequences(subset(fake_train_c, fake_clips), 1))
val_seqs   = (clips_to_sequences(subset(real_val_c,   real_clips), 0) +
              clips_to_sequences(subset(fake_val_c,   fake_clips), 1))
test_seqs  = (clips_to_sequences(subset(real_test_c,  real_clips), 0) +
              clips_to_sequences(subset(fake_test_c,  fake_clips), 1))
random.shuffle(train_seqs)

print(f"Video-level split (no leakage):")
print(f"  Train: {len(real_train_c)} real + {len(fake_train_c)} fake clips → {len(train_seqs)} sequences")
print(f"  Val  : {len(real_val_c)} real + {len(fake_val_c)} fake clips → {len(val_seqs)} sequences")
print(f"  Test : {len(real_test_c)} real + {len(fake_test_c)} fake clips → {len(test_seqs)} sequences")
print(f"  Sequence length: {SEQ_LEN} frames\n")

# ── Dataset ───────────────────────────────────────────────────────────────────
class SequenceDataset(Dataset):
    def __init__(self, sequences, transform):
        self.sequences = sequences
        self.transform = transform

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        frame_paths, label, clip_name = self.sequences[idx]
        spatial_frames = []
        freq_frames    = []
        for p in frame_paths:
            img = Image.open(p).convert("RGB")
            t   = self.transform(img)
            spatial_frames.append(t)
            freq_frames.append(rgb_to_freq_map(t))
        return torch.stack(spatial_frames), torch.stack(freq_frames), label, clip_name

train_loader = DataLoader(SequenceDataset(train_seqs, train_tf), batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(SequenceDataset(val_seqs,   val_tf),   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(SequenceDataset(test_seqs,  val_tf),   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=4, pin_memory=True)

# ── Frequency Stream CNN ───────────────────────────────────────────────────────
class FreqCNN(nn.Module):
    """Lightweight CNN for FFT magnitude maps (1-channel input)."""
    def __init__(self, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, out_dim),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

# ── FakeFormer Model ──────────────────────────────────────────────────────────
class FakeFormer(nn.Module):
    """
    Proposed Architecture:
      Spatial stream (EfficientNet-B4) + Frequency stream (FreqCNN)
      → per-frame fusion → Transformer encoder → CLS token → classifier
    """
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()

        # ── Spatial stream ────────────────────────────────────────────────────
        backbone = models.efficientnet_b4(pretrained=True)
        self.spatial_dim = backbone.classifier[1].in_features  # 1792
        self.spatial_cnn = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten()
        )

        # ── Frequency stream ──────────────────────────────────────────────────
        self.freq_dim = 512
        self.freq_cnn = FreqCNN(out_dim=self.freq_dim)

        # ── Fusion projection ─────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(self.spatial_dim + self.freq_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ── Positional encoding ───────────────────────────────────────────────
        self.pos_embed = nn.Parameter(torch.randn(1, SEQ_LEN + 1, d_model) * 0.02)

        # ── CLS token ─────────────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # ── Transformer encoder ───────────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # ── Classifier ────────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, spatial, freq):
        # spatial: (B, T, 3, H, W)
        # freq   : (B, T, 1, H, W)
        B, T = spatial.shape[:2]

        # Spatial features
        s = spatial.view(B * T, *spatial.shape[2:])
        s_feat = self.spatial_cnn(s)           # (B*T, spatial_dim)

        # Frequency features
        f = freq.view(B * T, *freq.shape[2:])
        f_feat = self.freq_cnn(f)              # (B*T, freq_dim)

        # Fuse
        fused = torch.cat([s_feat, f_feat], dim=1)   # (B*T, spatial_dim+freq_dim)
        fused = self.fusion(fused)                    # (B*T, d_model)
        fused = fused.view(B, T, -1)                  # (B, T, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)        # (B, 1, d_model)
        tokens = torch.cat([cls, fused], dim=1)        # (B, T+1, d_model)
        tokens = tokens + self.pos_embed[:, :T+1, :]

        # Transformer
        out = self.transformer(tokens)                 # (B, T+1, d_model)

        # CLS token output → classify
        return self.classifier(out[:, 0, :]).squeeze(1)  # (B,)

model = FakeFormer().to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: FakeFormer")
print(f"  Spatial stream : EfficientNet-B4 → {model.spatial_dim}-dim")
print(f"  Frequency stream: FreqCNN → {model.freq_dim}-dim")
print(f"  Fusion dim     : {D_MODEL}")
print(f"  Transformer    : {NUM_LAYERS} layers, {NHEAD} heads")
print(f"  Sequence len   : {SEQ_LEN} frames")
print(f"  Parameters     : {total_params/1e6:.1f}M\n")

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    clip_scores = defaultdict(list)
    clip_labels = {}

    with torch.no_grad():
        for spatial, freq, labels, clip_names in loader:
            spatial = spatial.to(device)
            freq    = freq.to(device)
            logits  = model(spatial, freq)
            probs   = torch.sigmoid(logits).cpu().numpy()
            for prob, label, clip in zip(probs, labels.numpy(), clip_names):
                clip_scores[clip].append(float(prob))
                clip_labels[clip] = int(label)

    video_labels = np.array([clip_labels[c] for c in clip_scores])
    video_probs  = np.array([np.mean(clip_scores[c]) for c in clip_scores])
    preds = (video_probs > 0.5).astype(int)

    acc = accuracy_score(video_labels, preds)
    auc = roc_auc_score(video_labels, video_probs)
    fpr, tpr, _ = roc_curve(video_labels, video_probs)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, video_labels, video_probs, clip_scores, clip_labels

# ── Training ──────────────────────────────────────────────────────────────────
best_val_auc = 0
history = {"train_loss": [], "val_acc": [], "val_auc": [], "val_eer": []}

torch.cuda.empty_cache()
print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    for step, (spatial, freq, labels, _) in enumerate(train_loader):
        spatial = spatial.to(device)
        freq    = freq.to(device)
        labels  = labels.float().to(device)

        loss = criterion(model(spatial, freq), labels) / ACCUM_STEPS
        loss.backward()
        total_loss += loss.item() * ACCUM_STEPS

        if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

    scheduler.step()
    avg_loss = total_loss / len(train_loader)
    val_acc, val_auc, val_eer, _, _, _, _ = evaluate(val_loader)

    history["train_loss"].append(avg_loss)
    history["val_acc"].append(val_acc)
    history["val_auc"].append(val_auc)
    history["val_eer"].append(val_eer)

    print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
          f"Val Acc: {val_acc*100:.1f}% | AUC: {val_auc:.4f} | EER: {val_eer*100:.2f}%")

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_auc": val_auc,
            "val_eer": val_eer,
            "config": {
                "seq_len": SEQ_LEN,
                "d_model": D_MODEL,
                "nhead": NHEAD,
                "num_layers": NUM_LAYERS,
            }
        }, os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best model saved (epoch {epoch})")

# ── Test ──────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("VIDEO-LEVEL TEST RESULTS")
print("="*60)
ckpt = torch.load(os.path.join(OUT_DIR, "best_model.pth"))
model.load_state_dict(ckpt["model_state_dict"])
print(f"Loaded best checkpoint from epoch {ckpt['epoch']}\n")

test_acc, test_auc, test_eer, test_labels, test_probs, clip_scores, clip_labels = evaluate(test_loader)

print(f"Test Accuracy : {test_acc*100:.2f}%")
print(f"Test AUC      : {test_auc:.4f}")
print(f"Test EER      : {test_eer*100:.2f}%\n")

print(f"{'':2} {'Clip':<52} {'GT':>6} {'Score':>7} {'Decision':>10}")
print("-" * 80)
for clip in sorted(clip_scores.keys()):
    score = np.mean(clip_scores[clip])
    gt    = "REAL" if clip_labels[clip] == 0 else "AI"
    pred  = "AI" if score > 0.5 else "REAL"
    mark  = "✓" if gt == pred else "✗"
    print(f"{mark}  {clip[:50]:<50} {gt:>6} {score:>7.3f} {pred:>10}")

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

fig.suptitle(
    f"FakeFormer: Freq-Spatial Transformer  |  Test AUC={test_auc:.4f}  EER={test_eer*100:.2f}%",
    color="#e0e0ff", fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

print(f"\nAll results saved → {OUT_DIR}/")
print(f"  best_model.pth")
print(f"  results.png")
