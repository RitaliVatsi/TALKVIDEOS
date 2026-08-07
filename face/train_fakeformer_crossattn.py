"""
FakeFormer v2: Cross-Attention Frequency-Spatial Fusion
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Novelty over FakeFormer v1 (concat fusion):

  Instead of concatenating spatial + frequency vectors, we extract
  FEATURE MAPS from both streams and apply cross-attention:

      Q  = spatial feature map tokens  (EfficientNet-B4 → 49 × 1792)
      K  = frequency feature map tokens (FreqCNN → 196 × 256)
      V  = frequency feature map tokens (FreqCNN → 196 × 256)

  This lets each spatial token (facial patch) SELECTIVELY ATTEND to
  frequency tokens (artifact patterns), explicitly modeling the spatial
  correspondence between face structure and manipulation artifacts.

  Face-swap artifacts (GAN blending boundaries, texture discontinuities)
  are spatially localized — they appear at the hairline, eyes, jaw.
  Cross-attention learns WHERE in the frequency map to look, conditioned
  on WHICH facial region is being examined.

Architecture:
  1. Spatial stream  : EfficientNet-B4 → feature map (B, 1792, 7, 7)
  2. Frequency stream: FreqCNNMap → feature map (B, 256, 14, 14)
  3. CrossAttentionFusion:
       - Flatten maps → sequences (49 and 196 tokens)
       - Project to d_model
       - Multi-head cross-attention (Q=spatial, K=V=frequency)
       - Residual + LayerNorm + Feed-Forward
       - Mean-pool spatial tokens → per-frame d_model vector
  4. Transformer encoder (4 heads, 4 layers) with CLS token
  5. CLS token → classifier

Results saved to: results/fakeformer_crossattn/

Usage:
    conda activate safeear_official
    python face/train_fakeformer_crossattn.py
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
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/fakeformer_crossattn"

SEQ_LEN       = 6
BATCH_SIZE    = 4
ACCUM_STEPS   = 4
EPOCHS        = 40
LR            = 1e-4
IMG_SIZE      = 224
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
SEED          = 42
D_MODEL       = 512
NHEAD         = 4
NUM_LAYERS    = 4
DROPOUT       = 0.3
FREQ_CHANNELS = 256   # FreqCNNMap output channels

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

# ── Frequency map (applied on tensor) ─────────────────────────────────────────
def rgb_to_freq_map(x):
    gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    fft  = torch.fft.fft2(gray)
    fft  = torch.fft.fftshift(fft)
    mag  = torch.log1p(torch.abs(fft))
    mag  = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.unsqueeze(0)

# ── Data loading ───────────────────────────────────────────────────────────────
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

# ── Frequency Stream CNN (returns feature MAP, not pooled vector) ─────────────
class FreqCNNMap(nn.Module):
    """
    4× stride-2 convolutions on (B, 1, 224, 224) → (B, 256, 14, 14).
    Returns spatial feature map for cross-attention, not a pooled vector.
    """
    def __init__(self, out_channels=FREQ_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,  32,  3, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.Conv2d(32, 64,  3, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)  # (B, 256, 14, 14)  →  196 tokens


# ── Cross-Attention Fusion ─────────────────────────────────────────────────────
class CrossAttentionFusion(nn.Module):
    """
    Cross-attention between spatial and frequency feature maps.

    Both streams produce 14×14 = 196 tokens (spatially matched grids):
      - Spatial: EfficientNet-B4 features[:6] → (160, 14, 14)
      - Frequency: FreqCNNMap → (256, 14, 14)

    Q = spatial tokens, K = V = frequency tokens.
    Each facial-patch token attends to the frequency token at the
    corresponding spatial location, learning where artifacts appear.

    Attention weights (196 × 196) are returned for visualization.
    """
    def __init__(self, spatial_dim, freq_dim, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.proj_q  = nn.Linear(spatial_dim, d_model)
        self.proj_kv = nn.Linear(freq_dim, d_model)
        self.attn    = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(d_model)
        self.drop    = nn.Dropout(dropout)

    def forward(self, spatial_map, freq_map, return_weights=False):
        # spatial_map: (B, 160, 14, 14) → 196 tokens
        # freq_map   : (B, 256, 14, 14) → 196 tokens
        s = spatial_map.flatten(2).permute(0, 2, 1)   # (B, 196, 160)
        f = freq_map.flatten(2).permute(0, 2, 1)       # (B, 196, 256)

        q  = self.proj_q(s)    # (B, 196, d_model)
        kv = self.proj_kv(f)   # (B, 196, d_model)

        # Cross-attention: each spatial patch attends to frequency tokens
        attn_out, weights = self.attn(q, kv, kv,
                                       need_weights=True,
                                       average_attn_weights=True)
        # weights: (B, 196, 196) — spatial→frequency attention map

        out = self.norm(q + self.drop(attn_out))       # (B, 196, d_model)
        out = out.mean(dim=1)                           # (B, d_model)

        if return_weights:
            return out, weights
        return out


# ── FakeFormer with Cross-Attention ───────────────────────────────────────────
class FakeFormerCA(nn.Module):
    """
    FakeFormer v2: replaces concatenation-based fusion with cross-attention.

    Key design decisions:
    - EfficientNet features extracted WITHOUT global avg pool → spatial map
    - FreqCNN extracts spatial map (no pooling) → preserves spatial locality
    - CrossAttentionFusion: Q=spatial, K=V=frequency → artifact localization
    - Same Transformer + CLS token temporal modeling as v1
    """
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()

        # ── Spatial stream: features[:6] → (160, 14, 14) ─────────────────────
        # Using an intermediate layer gives 14×14 resolution matching FreqCNN,
        # and 160-dim channels instead of 1792 — 11× fewer params in proj_q.
        # Frozen because pretrained features are already strong face descriptors
        # and the dataset is too small to fine-tune them without overfitting.
        backbone = models.efficientnet_b4(pretrained=True)
        self.spatial_dim = 160
        self.spatial_cnn = backbone.features[:6]   # (B, 160, 14, 14)
        for p in self.spatial_cnn.parameters():
            p.requires_grad = False

        # ── Frequency stream (feature map) ────────────────────────────────────
        self.freq_dim = FREQ_CHANNELS
        self.freq_cnn = FreqCNNMap(out_channels=self.freq_dim)   # (B, 256, 14, 14)

        # ── Cross-attention fusion ─────────────────────────────────────────────
        # Both streams now produce 196 tokens at matched 14×14 grids.
        # Fusion dropout is 0.1 (lighter than Transformer dropout=0.3)
        # to avoid killing cross-attention gradients on small data.
        self.fusion = CrossAttentionFusion(
            spatial_dim=self.spatial_dim,
            freq_dim=self.freq_dim,
            d_model=d_model,
            nhead=nhead,
            dropout=0.1,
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

    def forward(self, spatial, freq, return_weights=False):
        # spatial: (B, T, 3, H, W)
        # freq   : (B, T, 1, H, W)
        B, T = spatial.shape[:2]

        s = spatial.view(B * T, *spatial.shape[2:])  # (B*T, 3, H, W)
        f = freq.view(B * T, *freq.shape[2:])         # (B*T, 1, H, W)

        s_map = self.spatial_cnn(s)   # (B*T, 160, 14, 14)
        f_map = self.freq_cnn(f)      # (B*T, 256, 14, 14)

        if return_weights:
            fused, weights = self.fusion(s_map, f_map, return_weights=True)
        else:
            fused = self.fusion(s_map, f_map)

        fused = fused.view(B, T, -1)                   # (B, T, d_model)

        cls    = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, fused], dim=1)         # (B, T+1, d_model)
        tokens = tokens + self.pos_embed[:, :T+1, :]

        out    = self.transformer(tokens)               # (B, T+1, d_model)
        logit  = self.classifier(out[:, 0, :]).squeeze(1)

        if return_weights:
            return logit, weights
        return logit


model = FakeFormerCA().to(device)
total_params   = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params  = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"Model: FakeFormerCA (Cross-Attention Fusion)")
print(f"  Spatial stream : EfficientNet-B4 features[:6] → ({model.spatial_dim}, 14, 14) = 196 tokens [FROZEN]")
print(f"  Frequency stream: FreqCNNMap → ({model.freq_dim}, 14, 14) = 196 tokens")
print(f"  Fusion         : CrossAttention (Q=spatial 196×{model.spatial_dim}, K/V=freq 196×{model.freq_dim})")
print(f"  Transformer    : {NUM_LAYERS} layers, {NHEAD} heads, d_model={D_MODEL}")
print(f"  Sequence len   : {SEQ_LEN} frames")
print(f"  Trainable params: {total_params/1e6:.1f}M")
print(f"  Frozen params  : {frozen_params/1e6:.1f}M\n")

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
    acc   = accuracy_score(video_labels, preds)
    auc   = roc_auc_score(video_labels, video_probs)
    fpr, tpr, _ = roc_curve(video_labels, video_probs)
    eer   = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, video_labels, video_probs, clip_scores, clip_labels

# ── Training ──────────────────────────────────────────────────────────────────
best_val_auc = 0
history = {"train_loss": [], "val_acc": [], "val_auc": [], "val_eer": []}

torch.cuda.empty_cache()
print("Training FakeFormerCA...\n")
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
                "seq_len": SEQ_LEN, "d_model": D_MODEL,
                "nhead": NHEAD, "num_layers": NUM_LAYERS,
            }
        }, os.path.join(OUT_DIR, "best_model.pth"))
        print(f"           ↑ Best model saved (epoch {epoch})")

# ── Test ──────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("VIDEO-LEVEL TEST RESULTS — FakeFormerCA")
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

# ── Visualize results ─────────────────────────────────────────────────────────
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
    f"FakeFormerCA: Cross-Attn Fusion  |  Test AUC={test_auc:.4f}  EER={test_eer*100:.2f}%",
    color="#e0e0ff", fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

# ── Visualize cross-attention weights for one test sample ─────────────────────
print("Generating cross-attention visualization...")

model.eval()
sample_spatial, sample_freq, sample_label, sample_clip = next(iter(test_loader))
sample_spatial = sample_spatial[:1].to(device)
sample_freq    = sample_freq[:1].to(device)

with torch.no_grad():
    _, weights = model(sample_spatial, sample_freq, return_weights=True)

# weights: (B*T, 196, 196) — spatial→frequency attention at matched 14×14 grids
w = weights[0].cpu().numpy()   # (196, 196)
attn_spatial = w.mean(axis=1).reshape(14, 14)  # how much each spatial patch attends overall
attn_freq    = w.mean(axis=0).reshape(14, 14)  # how much each freq token receives attention

fig2, axes2 = plt.subplots(1, 3, figsize=(13, 4))
fig2.patch.set_facecolor("#0f0f1a")

# Original frame (first frame of first sequence)
orig_img = Image.open(test_seqs[0][0][0]).convert("RGB").resize((224, 224))
axes2[0].imshow(orig_img)
axes2[0].set_title("Input Face Frame", color="#e0e0ff")
axes2[0].axis("off")

# Attention over spatial tokens (7×7 → shows which face regions are active)
im1 = axes2[1].imshow(attn_spatial, cmap="hot", interpolation="bilinear")
axes2[1].set_title("Cross-Attn: Spatial Heatmap\n(which face patches query freq most)", color="#e0e0ff")
axes2[1].axis("off")
fig2.colorbar(im1, ax=axes2[1], fraction=0.046)

im2 = axes2[2].imshow(attn_freq, cmap="viridis", interpolation="bilinear")
axes2[2].set_title("Cross-Attn: Frequency Heatmap\n(which freq tokens are most attended)", color="#e0e0ff")
axes2[2].axis("off")
fig2.colorbar(im2, ax=axes2[2], fraction=0.046)

fig2.suptitle(
    f"Cross-Attention Visualization  |  Clip: {sample_clip[0][:40]}  |  GT: {'REAL' if sample_label[0]==0 else 'FAKE'}",
    color="#e0e0ff", fontsize=11
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "crossattn_visualization.png"), dpi=150, bbox_inches="tight",
            facecolor=fig2.get_facecolor())
plt.close()

print(f"\nAll results saved → {OUT_DIR}/")
print(f"  best_model.pth")
print(f"  results.png")
print(f"  crossattn_visualization.png")
