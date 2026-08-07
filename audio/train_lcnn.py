"""
LCNN Baseline — Audio Deepfake Detector
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Wu et al., "Light CNN for Deep Face Representation with Noisy Labels," 2015.
Adapted for audio anti-spoofing: LCNN on LFCC/mel-spectrogram features.
Classic baseline used in ASVSpoof challenges.

Architecture:
  - 80-bin mel-spectrogram input
  - Light CNN with Max Feature Map (MFM) activations
  - FC classifier

Results saved to: results/lcnn/

Usage:
    conda activate safeear_official
    python audio/train_lcnn.py
"""

import os, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import torchaudio
import torchaudio.transforms as AT
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/SafeEar/datas/TalkVid"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/lcnn"

SAMPLE_RATE = 16000
MAX_LEN     = 64600   # ~4 seconds
N_MELS      = 80
N_FFT       = 512
HOP_LEN     = 160
BATCH_SIZE  = 32
EPOCHS      = 60
LR          = 1e-3
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Mel-spectrogram ───────────────────────────────────────────────────────────
mel_transform = AT.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LEN,
    n_mels=N_MELS, f_min=0, f_max=8000,
).to(device)

def load_audio(path, max_len=MAX_LEN):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = wav.mean(dim=0)   # mono
    if wav.shape[0] > max_len:
        start = random.randint(0, wav.shape[0] - max_len)
        wav   = wav[start:start + max_len]
    else:
        wav = F.pad(wav, (0, max_len - wav.shape[0]))
    return wav

# ── Dataset ───────────────────────────────────────────────────────────────────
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
    def __init__(self, samples):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav = load_audio(path)
        return wav, label, Path(path).stem

train_loader = DataLoader(AudioDataset(train_samples), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(AudioDataset(val_samples),   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(AudioDataset(test_samples),  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ── Max Feature Map (MFM) activation ─────────────────────────────────────────
class MFM(nn.Module):
    """Selects max over two halves of channels — competitive activation."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return torch.max(x1, x2)

# ── LCNN ──────────────────────────────────────────────────────────────────────
class LCNN(nn.Module):
    def __init__(self, n_mels=N_MELS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 5, padding=2), MFM(),         # → 32 ch
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 1), MFM(),                   # → 32
            nn.Conv2d(32, 96, 3, padding=1), MFM(),        # → 48
            nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 96, 1), MFM(),                   # → 48
            nn.Conv2d(48, 128, 3, padding=1), MFM(),       # → 64
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 1), MFM(),                  # → 64
            nn.Conv2d(64, 64, 3, padding=1), MFM(),        # → 32
            nn.Conv2d(32, 64, 1), MFM(),                   # → 32
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 256), MFM(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)

model     = LCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model : LCNN (Wu et al., 2015) — mel-spectrogram input")
print(f"Params: {total_params/1e6:.2f}M\n")

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    clip_scores = {}; clip_labels = {}
    with torch.no_grad():
        for wavs, labels, names in loader:
            wavs = wavs.to(device)
            mel  = torch.log1p(mel_transform(wavs)).unsqueeze(1)  # (B,1,n_mels,T)
            probs = torch.sigmoid(model(mel)).cpu().numpy()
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

# ── Train ─────────────────────────────────────────────────────────────────────
best_val_auc = 0
print("Training...\n")
for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0
    for wavs, labels, _ in train_loader:
        wavs = wavs.to(device); labels = labels.float().to(device)
        mel  = torch.log1p(mel_transform(wavs)).unsqueeze(1)
        optimizer.zero_grad()
        loss = criterion(model(mel), labels)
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
print(f"\n{'='*50}\nLCNN Test:  Acc={test_acc*100:.2f}%  AUC={test_auc:.4f}  EER={test_eer*100:.2f}%\n{'='*50}")

fpr, tpr, _ = roc_curve(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6,5)); fig.patch.set_facecolor("#0f0f1a"); ax.set_facecolor("#13131f")
ax.tick_params(colors="#888"); ax.spines[:].set_color("#2a2a3e"); ax.grid(True, color="#2a2a3e", lw=0.6, ls="--")
ax.plot(fpr*100, tpr*100, color="#ffd700", lw=2.5, label=f"LCNN AUC={test_auc:.4f}")
ax.plot([0,100],[0,100], color="#555", lw=1, ls="--")
ax.scatter([test_eer*100],[(1-test_eer)*100], color="#ff6b6b", s=80, zorder=5, label=f"EER={test_eer*100:.2f}%")
ax.legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff"); ax.set_title("LCNN — ROC Curve (Test)", color="#e0e0ff")
ax.set_xlabel("FPR (%)", color="#aaa"); ax.set_ylabel("TPR (%)", color="#aaa")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close()
print(f"Results saved → {OUT_DIR}/")
