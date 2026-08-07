"""
RawNet2 Baseline — Audio Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal
Graph Attention Networks," Interspeech 2021 / RawNet2.

End-to-end raw waveform processing:
  - Sinc filter bank (learnable band-pass filters)
  - Residual blocks with FMS (Feature Map Scaling)
  - GRU for temporal aggregation
  - FC classifier

Results saved to: results/rawnet2/

Usage:
    conda activate safeear_official
    python audio/train_rawnet2.py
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
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/rawnet2"

SAMPLE_RATE = 16000
MAX_LEN     = 64600
BATCH_SIZE  = 24
EPOCHS      = 60
LR          = 1e-3
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Sinc filter bank ──────────────────────────────────────────────────────────
class SincConv(nn.Module):
    """Learnable sinc filter bank operating directly on raw waveform."""
    def __init__(self, out_channels=128, kernel_size=1024, sr=16000, stride=1):
        super().__init__()
        assert kernel_size % 2 == 0
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.stride       = stride
        self.sr           = sr

        # Initialize with mel-spaced filter bank
        low_hz  = 30.0
        high_hz = sr / 2 - 200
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
        f1   = low  / self.sr
        f2   = high / self.sr
        n    = self.n_
        filters = 2 * (f2 * torch.sinc(2 * f2 * n) - f1 * torch.sinc(2 * f1 * n))
        filters = torch.cat([filters, filters.flip(dims=[1])], dim=1)  # (C, kernel_size)
        filters = filters * self.window_                                 # apply window after concat
        filters = filters.unsqueeze(1)
        return F.conv1d(x, filters, stride=self.stride, padding=self.kernel_size // 2)

# ── ResBlock with FMS ─────────────────────────────────────────────────────────
class FMSBlock(nn.Module):
    """Residual block with Feature Map Scaling (channel-wise attention)."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels), nn.LeakyReLU(0.3),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        # FMS: sigmoid gate over mean-pooled features
        self.fms = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(channels, channels), nn.Sigmoid(),
        )
        self.act = nn.LeakyReLU(0.3)

    def forward(self, x):
        out   = self.conv2(self.conv1(x))
        scale = self.fms(out).unsqueeze(-1)
        return self.act(out * scale + x)

# ── RawNet2 ───────────────────────────────────────────────────────────────────
class RawNet2(nn.Module):
    def __init__(self, sinc_out=128, d_model=128, gru_layers=3):
        super().__init__()
        self.sinc = SincConv(sinc_out, kernel_size=1024, sr=SAMPLE_RATE, stride=16)
        self.bn0  = nn.BatchNorm1d(sinc_out)
        self.act0 = nn.LeakyReLU(0.3)
        self.pool = nn.MaxPool1d(3)

        # Residual stack
        self.res_blocks = nn.Sequential(
            FMSBlock(sinc_out),
            FMSBlock(sinc_out),
            nn.Conv1d(sinc_out, d_model, 1), nn.BatchNorm1d(d_model), nn.LeakyReLU(0.3),
            FMSBlock(d_model),
            FMSBlock(d_model),
            FMSBlock(d_model),
            FMSBlock(d_model),
        )
        self.gru  = nn.GRU(d_model, d_model, gru_layers, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LeakyReLU(0.3),
            nn.Dropout(0.5),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        # x: (B, T) raw waveform
        x = x.unsqueeze(1)                     # (B, 1, T)
        x = self.sinc(x)                        # (B, C, T')
        x = self.act0(self.bn0(x))
        x = self.pool(x)
        x = self.res_blocks(x)                  # (B, d_model, T'')
        x, _ = self.gru(x.transpose(1, 2))      # (B, T'', d_model)
        x = x[:, -1]                            # last hidden state
        return self.head(x).squeeze(1)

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

model     = RawNet2().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model : RawNet2 (Jung et al., Interspeech 2021)")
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
print(f"\n{'='*50}\nRawNet2 Test:  Acc={test_acc*100:.2f}%  AUC={test_auc:.4f}  EER={test_eer*100:.2f}%\n{'='*50}")

fpr, tpr, _ = roc_curve(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6,5)); fig.patch.set_facecolor("#0f0f1a"); ax.set_facecolor("#13131f")
ax.tick_params(colors="#888"); ax.spines[:].set_color("#2a2a3e"); ax.grid(True, color="#2a2a3e", lw=0.6, ls="--")
ax.plot(fpr*100, tpr*100, color="#00d4aa", lw=2.5, label=f"RawNet2 AUC={test_auc:.4f}")
ax.plot([0,100],[0,100], color="#555", lw=1, ls="--")
ax.scatter([test_eer*100],[(1-test_eer)*100], color="#ff6b6b", s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff"); ax.set_title("RawNet2 — ROC Curve (Test)", color="#e0e0ff")
ax.set_xlabel("FPR (%)", color="#aaa"); ax.set_ylabel("TPR (%)", color="#aaa")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close()
print(f"Results saved → {OUT_DIR}/")
