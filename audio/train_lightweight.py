"""
LightAudioNet: Lightweight 3-Stream Audio Deepfake Detector
============================================================
Three feature streams — no pretrained model, no HuBERT, trained from scratch:
  1. LFCC  (40-dim) — linear-scale cepstral envelope
  2. Mel   (80-dim) — mel-scale spectral shape
  3. Group Delay (257-dim) — phase discontinuities at synthesis boundaries

Novelty: Shows a compact (<1M param) model trained purely on spectral/phase
features matches or approaches SafeEar on TalkVid-Fake, without needing
a 94M-parameter HuBERT backbone.

Usage:
    conda activate safeear_official
    python audio/train_lightweight.py

Results → results/lightweight_audio/
"""

import os, random, math
import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────────────────
TRAIN_TSV   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/train.tsv"
VAL_TSV     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/val.tsv"
TEST_TSV    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.tsv"
TRAIN_PROTO = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/train.txt"
VAL_PROTO   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/val.txt"
TEST_PROTO  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.txt"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/lightweight_audio"

SAMPLE_RATE = 16000
MAX_LEN     = 64600       # ~4 sec at 16kHz
N_FFT       = 512
HOP         = 160
EPOCHS      = 80
LR          = 1e-3
BATCH_SIZE  = 16
SEED        = 42
PATIENCE    = 20

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Data loading ────────────────────────────────────────────────────────────────
def load_protocol(tsv_path, proto_path):
    with open(tsv_path) as f:
        lines = f.read().strip().split("\n")
    audio_dir = lines[0]
    files = {Path(l).stem: os.path.join(audio_dir, l) for l in lines[1:] if l}

    samples = []
    with open(proto_path) as f:
        for line in f:
            parts = line.strip().split()
            clip_id, label = parts[1], parts[4]
            label_int = 0 if label == "bonafide" else 1
            if clip_id in files:
                samples.append((files[clip_id], label_int))
    return samples

# ── Feature extractors ──────────────────────────────────────────────────────────
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
    n_mels=80, f_min=0, f_max=8000
)
lfcc_transform = T.LFCC(
    sample_rate=SAMPLE_RATE, n_filter=40, n_lfcc=40,
    speckwargs={"n_fft": N_FFT, "hop_length": HOP, "center": False}
)

def compute_group_delay(wav):
    """
    Modified group delay: GD(w,t) = Re(STFT(n*x[n]) * conj(STFT(x[n]))) / |STFT(x[n])|^2
    Captures phase discontinuities where TTS stitches phonemes.
    """
    window = torch.hann_window(N_FFT).to(wav.device)
    t_axis = torch.arange(wav.shape[-1], dtype=torch.float32, device=wav.device)
    X  = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP,
                    window=window, return_complex=True)         # (F, T)
    Xt = torch.stft((wav.squeeze(0) * t_axis), n_fft=N_FFT, hop_length=HOP,
                    window=window, return_complex=True)
    gd = torch.real(Xt * X.conj()) / (X.abs().pow(2) + 1e-8)  # (F, T)
    # Clip outliers and normalise
    gd = torch.clamp(gd, -200, 200)
    gd = (gd - gd.mean()) / (gd.std() + 1e-8)
    return gd.unsqueeze(0)  # (1, F, T)

def extract_features(wav):
    mel = mel_transform(wav)                         # (1, 80, T)
    mel = torch.log1p(mel)
    lfcc = lfcc_transform(wav)                       # (1, 40, T)
    gd   = compute_group_delay(wav)                  # (1, 257, T)

    # Align time dimension
    T_min = min(mel.shape[-1], lfcc.shape[-1], gd.shape[-1])
    return mel[..., :T_min], lfcc[..., :T_min], gd[..., :T_min]

# ── Dataset ─────────────────────────────────────────────────────────────────────
class AudioDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav, sr = torchaudio.load(path)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if wav.shape[1] > MAX_LEN:
            wav = wav[:, :MAX_LEN]
        else:
            wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
        mel, lfcc, gd = extract_features(wav)
        return mel, lfcc, gd, label

def pad_collate(batch):
    mels, lfccs, gds, labels = zip(*batch)
    T = min(m.shape[-1] for m in mels)
    mels  = torch.stack([m[..., :T] for m in mels])
    lfccs = torch.stack([l[..., :T] for l in lfccs])
    gds   = torch.stack([g[..., :T] for g in gds])
    return mels, lfccs, gds, torch.tensor(labels)

# ── Model ───────────────────────────────────────────────────────────────────────
class StreamCNN(nn.Module):
    """Lightweight CNN for one feature stream: (B, 1, F, T) → (B, 128)"""
    def __init__(self, freq_bins):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,  32, kernel_size=3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)  # (B, 128)

class LightAudioNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_cnn  = StreamCNN(80)
        self.lfcc_cnn = StreamCNN(40)
        self.gd_cnn   = StreamCNN(257)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, mel, lfcc, gd):
        f_mel  = self.mel_cnn(mel)
        f_lfcc = self.lfcc_cnn(lfcc)
        f_gd   = self.gd_cnn(gd)
        return self.classifier(torch.cat([f_mel, f_lfcc, f_gd], dim=-1))

# ── EER ─────────────────────────────────────────────────────────────────────────
def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return round((fpr[idx] + fnr[idx]) / 2 * 100, 2)

# ── Training ────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer=None, is_train=True):
    model.train(is_train)
    total_loss, all_scores, all_labels = 0, [], []
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(is_train):
        for mel, lfcc, gd, labels in loader:
            mel, lfcc, gd, labels = mel.to(device), lfcc.to(device), gd.to(device), labels.to(device)
            logits = model(mel, lfcc, gd)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            all_scores.extend(probs); all_labels.extend(labels.cpu().numpy())
    auc = roc_auc_score(all_labels, all_scores)
    eer = compute_eer(np.array(all_scores), np.array(all_labels))
    return total_loss / len(loader), auc, eer

def main():
    train_samples = load_protocol(TRAIN_TSV, TRAIN_PROTO)
    val_samples   = load_protocol(VAL_TSV,   VAL_PROTO)
    test_samples  = load_protocol(TEST_TSV,  TEST_PROTO)
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    train_loader = DataLoader(AudioDataset(train_samples), batch_size=BATCH_SIZE,
                              shuffle=True,  collate_fn=pad_collate, num_workers=4)
    val_loader   = DataLoader(AudioDataset(val_samples),   batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=pad_collate, num_workers=4)
    test_loader  = DataLoader(AudioDataset(test_samples),  batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=pad_collate, num_workers=4)

    model = LightAudioNet().to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {total_params:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_eer, best_epoch, patience_count = 100.0, 0, 0
    history = {"train_loss": [], "val_auc": [], "val_eer": []}

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_auc, tr_eer = run_epoch(model, train_loader, optimizer, is_train=True)
        val_loss, val_auc, val_eer = run_epoch(model, val_loader, is_train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_auc"].append(val_auc)
        history["val_eer"].append(val_eer)

        print(f"Epoch {epoch:3d} | Loss {tr_loss:.4f} | Val AUC {val_auc:.4f} | Val EER {val_eer:.2f}%")

        if val_eer < best_eer:
            best_eer, best_epoch = val_eer, epoch
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pth"))
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # ── Test evaluation ──────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pth")))
    _, test_auc, test_eer = run_epoch(model, test_loader, is_train=False)
    acc = None
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for mel, lfcc, gd, labels in test_loader:
            mel, lfcc, gd = mel.to(device), lfcc.to(device), gd.to(device)
            logits = model(mel, lfcc, gd)
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels.numpy())
    acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

    print(f"\n{'='*50}")
    print(f"  LightAudioNet Test Results")
    print(f"  Best checkpoint: epoch {best_epoch}")
    print(f"  AUC      : {test_auc:.4f}")
    print(f"  EER      : {test_eer:.2f}%")
    print(f"  Accuracy : {acc:.2f}%")
    print(f"  Params   : {total_params:.2f}M  (SafeEar ~94M)")
    print(f"{'='*50}")

    # ── Plot ─────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.patch.set_facecolor("#1a1a2e")
    for ax in axes: ax.set_facecolor("#1a1a2e")

    axes[0].plot(history["train_loss"], color="#e05c5c"); axes[0].set_title("Training Loss", color="white"); axes[0].tick_params(colors="white")
    axes[1].plot(history["val_auc"],    color="#00c8a0"); axes[1].set_title(f"Val AUC (Test={test_auc:.4f})", color="white"); axes[1].tick_params(colors="white"); axes[1].axhline(test_auc, color="#00c8a0", linestyle="--")
    axes[2].plot(history["val_eer"],    color="#f5a623"); axes[2].set_title(f"Val EER (Test={test_eer:.2f}%)", color="white"); axes[2].tick_params(colors="white"); axes[2].axhline(test_eer, color="#f5a623", linestyle="--")
    for ax in axes: [s.set_color("#444") for s in ax.spines.values()]
    fig.suptitle(f"LightAudioNet — LFCC + Mel + Group Delay | Test AUC={test_auc:.4f}  EER={test_eer:.2f}%", color="white", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "results.png"), dpi=150, bbox_inches="tight")
    print(f"Plot → {OUT_DIR}/results.png")

if __name__ == "__main__":
    main()
