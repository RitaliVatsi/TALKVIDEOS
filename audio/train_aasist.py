"""
AASIST Baseline — Audio Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal
Graph Attention Networks," ICASSP 2022.

Simplified faithful implementation:
  - RawNet2-style sinc filter frontend
  - Spectral + temporal graph attention (HS-GAL)
  - Heterogeneous pooling for final classification

Results saved to: results/aasist/

Usage:
    conda activate safeear_official
    python audio/train_aasist.py
"""

import os, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import torchaudio
import math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/SafeEar/datas/TalkVid"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/aasist"

SAMPLE_RATE = 16000
MAX_LEN     = 64600
BATCH_SIZE  = 24
EPOCHS      = 60
LR          = 1e-4
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Sinc filter bank (same as RawNet2) ────────────────────────────────────────
class SincConv(nn.Module):
    def __init__(self, out_channels=70, kernel_size=128, sr=16000, stride=16):
        super().__init__()
        assert kernel_size % 2 == 0
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.stride       = stride
        self.sr           = sr
        low_hz  = 30.0; high_hz = sr / 2 - 200
        mel     = np.linspace(self._hz2mel(low_hz), self._hz2mel(high_hz), out_channels + 1)
        hz      = self._mel2hz(mel)
        self.low_hz_  = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))
        n = (kernel_size - 1) / 2.0
        self.register_buffer("n_", 2 * math.pi * torch.arange(-n, 0).view(1, -1) / sr)
        self.register_buffer("window_", torch.hamming_window(kernel_size))

    @staticmethod
    def _hz2mel(hz): return 2595 * np.log10(1 + hz / 700)
    @staticmethod
    def _mel2hz(mel): return 700 * (10**(mel / 2595) - 1)

    def forward(self, x):
        low  = 50 + torch.abs(self.low_hz_)
        high = torch.clamp(low + torch.abs(self.band_hz_), 50, self.sr / 2 - 50)
        f1 = low / self.sr; f2 = high / self.sr; n = self.n_
        filters = 2 * (f2 * torch.sinc(2 * f2 * n) - f1 * torch.sinc(2 * f1 * n))
        filters = torch.cat([filters, filters.flip(dims=[1])], dim=1)
        filters = filters * self.window_
        filters = filters.unsqueeze(1)
        return F.conv1d(x, filters, stride=self.stride, padding=self.kernel_size // 2)

# ── Graph Attention Layer (simplified AASIST HS-GAL) ─────────────────────────
class GraphAttention(nn.Module):
    """
    Multi-head graph self-attention over spectro-temporal node features.
    Nodes = frequency bins (spectral) or time steps (temporal).
    """
    def __init__(self, in_dim, out_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = out_dim // num_heads
        self.q = nn.Linear(in_dim, out_dim)
        self.k = nn.Linear(in_dim, out_dim)
        self.v = nn.Linear(in_dim, out_dim)
        self.proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape
        H = self.num_heads; D = self.head_dim
        q = self.q(x).view(B, N, H, D).transpose(1, 2)
        k = self.k(x).view(B, N, H, D).transpose(1, 2)
        v = self.v(x).view(B, N, H, D).transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / self.scale, dim=-1)
        out  = (attn @ v).transpose(1, 2).contiguous().view(B, N, H * D)
        return self.norm(self.proj(out) + x)

# ── AASIST Model ──────────────────────────────────────────────────────────────
class AASIST(nn.Module):
    def __init__(self, sinc_out=70, d_model=64):
        super().__init__()
        # Frontend: sinc filters
        self.sinc = SincConv(sinc_out, kernel_size=128, sr=SAMPLE_RATE, stride=16)
        self.bn0  = nn.BatchNorm1d(sinc_out)

        # Encoder: reshape to spectro-temporal nodes
        # After sinc: (B, sinc_out, T_frames)
        # Treat sinc_out as spectral nodes, T as temporal nodes
        self.spec_proj = nn.Linear(sinc_out, d_model)
        self.temp_proj = nn.Conv1d(sinc_out, d_model, 1)

        # Downsample before attention to avoid OOM (4000→128 time steps)
        self.time_pool = nn.AdaptiveAvgPool1d(128)

        # Spectral graph attention
        self.spec_gat1 = GraphAttention(d_model, d_model)
        self.spec_gat2 = GraphAttention(d_model, d_model)

        # Temporal graph attention
        self.temp_gat1 = GraphAttention(d_model, d_model)
        self.temp_gat2 = GraphAttention(d_model, d_model)

        # Heterogeneous pooling + classifier
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        # x: (B, T) raw waveform
        x = x.unsqueeze(1)                                      # (B, 1, T)
        x = F.leaky_relu(self.bn0(self.sinc(x)), 0.3)          # (B, sinc_out, T')
        x = self.time_pool(x)                                   # (B, sinc_out, 128)

        # Spectral stream: (B, 128, sinc_out)
        xs = x.transpose(1, 2)                    # (B, 128, sinc_out)
        xs = self.spec_proj(xs)                    # (B, 128, d_model)
        xs = self.spec_gat1(xs)
        xs = self.spec_gat2(xs)
        xs = self.pool(xs.transpose(1, 2)).squeeze(-1)  # (B, d_model)

        # Temporal stream: treat freq as features, time as sequence
        xt = self.temp_proj(x)                     # (B, d_model, T')
        xt = xt.transpose(1, 2)                    # (B, T', d_model)
        xt = self.temp_gat1(xt)
        xt = self.temp_gat2(xt)
        xt = self.pool(xt.transpose(1, 2)).squeeze(-1)  # (B, d_model)

        # Heterogeneous pooling: concat spectral + temporal
        out = torch.cat([xs, xt], dim=-1)          # (B, 2*d_model)
        return self.head(out).squeeze(1)

# ── Dataset ───────────────────────────────────────────────────────────────────
def load_audio(path):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = wav.mean(dim=0)
    if wav.shape[0] > MAX_LEN:
        start = random.randint(0, wav.shape[0] - MAX_LEN)
        wav = wav[start:start + MAX_LEN]
    else:
        wav = F.pad(wav, (0, MAX_LEN - wav.shape[0]))
    return wav

def parse_manifest(split):
    txt_path  = Path(DATA_DIR) / f"{split}.txt"
    audio_dir = Path(DATA_DIR) / "audio" / split
    samples   = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5: continue
            name  = parts[1]
            label = 1 if parts[4] == "spoof" else 0
            path  = audio_dir / f"{name}.flac"
            if path.exists():
                samples.append((str(path), label))
    return samples

train_samples = parse_manifest("train")
val_samples   = parse_manifest("val")
test_samples  = parse_manifest("test")
random.shuffle(train_samples)
print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}\n")

class AudioDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return load_audio(path), label, Path(path).stem

train_loader = DataLoader(AudioDataset(train_samples), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(AudioDataset(val_samples),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(AudioDataset(test_samples),  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

model     = AASIST().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model : AASIST (Jung et al., ICASSP 2022)")
print(f"Params: {total_params/1e6:.2f}M\n")

def evaluate(loader):
    model.eval()
    clip_scores = {}; clip_labels = {}
    with torch.no_grad():
        for wavs, labels, names in loader:
            probs = torch.sigmoid(model(wavs.to(device))).cpu().numpy()
            for p, l, name in zip(probs, labels.numpy(), names):
                base = name.replace("real_", "").replace("fake_", "")
                clip_scores[base] = float(p); clip_labels[base] = int(l)
    vl = np.array(list(clip_labels.values()))
    vp = np.array([clip_scores[k] for k in clip_labels])
    acc = accuracy_score(vl, (vp > 0.5).astype(int))
    auc = roc_auc_score(vl, vp)
    fpr, tpr, _ = roc_curve(vl, vp)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, vl, vp

best_val_auc = 0
print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0
    for wavs, labels, _ in train_loader:
        wavs = wavs.to(device); labels = labels.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(wavs), labels)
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
print(f"\n{'='*50}\nAASIST Test:  Acc={test_acc*100:.2f}%  AUC={test_auc:.4f}  EER={test_eer*100:.2f}%\n{'='*50}")

fpr, tpr, _ = roc_curve(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6,5)); fig.patch.set_facecolor("#0f0f1a"); ax.set_facecolor("#13131f")
ax.tick_params(colors="#888"); ax.spines[:].set_color("#2a2a3e"); ax.grid(True, color="#2a2a3e", lw=0.6, ls="--")
ax.plot(fpr*100, tpr*100, color="#7b68ee", lw=2.5, label=f"AASIST AUC={test_auc:.4f}")
ax.plot([0,100],[0,100], color="#555", lw=1, ls="--")
ax.scatter([test_eer*100],[(1-test_eer)*100], color="#ff6b6b", s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff"); ax.set_title("AASIST — ROC Curve (Test)", color="#e0e0ff")
ax.set_xlabel("FPR (%)", color="#aaa"); ax.set_ylabel("TPR (%)", color="#aaa")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close()
print(f"Results saved → {OUT_DIR}/")
