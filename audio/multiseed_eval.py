"""
Multi-Seed Evaluation for LightAudioNet
=========================================
Trains the full Mel+LFCC+GD model with 3 seeds and reports mean ± std
for AUC, EER, and Accuracy.

Usage:
    cd /media/krishna/.../talkvideos/SafeEar
    conda run -n safeear_official python ../audio/multiseed_eval.py
"""

import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
import pathlib

# ── Config ──────────────────────────────────────────────────────────────────
TRAIN_TSV   = "datas/TalkVid/train.tsv"
VAL_TSV     = "datas/TalkVid/val.tsv"
TEST_TSV    = "datas/TalkVid/test.tsv"
TRAIN_PROTO = "datas/TalkVid/train.txt"
VAL_PROTO   = "datas/TalkVid/val.txt"
TEST_PROTO  = "datas/TalkVid/test.txt"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/multiseed"

SAMPLE_RATE = 16000
MAX_LEN     = 64600
N_FFT       = 512
HOP         = 160
EPOCHS      = 80
LR          = 1e-3
BATCH_SIZE  = 16
PATIENCE    = 20
SEEDS       = [42, 123, 456]

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Data ────────────────────────────────────────────────────────────────────
def load_protocol(tsv_path, proto_path):
    with open(tsv_path) as f:
        lines = f.read().strip().split("\n")
    audio_dir = lines[0]
    files = {pathlib.Path(l).stem: os.path.join(audio_dir, l) for l in lines[1:] if l}
    samples = []
    with open(proto_path) as f:
        for line in f:
            parts = line.strip().split()
            clip_id, label = parts[1], parts[4]
            if clip_id in files:
                samples.append((files[clip_id], 0 if label == "bonafide" else 1))
    return samples

mel_transform  = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=80)
lfcc_transform = T.LFCC(sample_rate=SAMPLE_RATE, n_filter=40, n_lfcc=40,
                         speckwargs={"n_fft": N_FFT, "hop_length": HOP, "center": False})

def compute_group_delay(wav):
    window = torch.hann_window(N_FFT).to(wav.device)
    t_axis = torch.arange(wav.shape[-1], dtype=torch.float32, device=wav.device)
    X  = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    Xt = torch.stft(wav.squeeze(0) * t_axis, n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    gd = torch.real(Xt * X.conj()) / (X.abs().pow(2) + 1e-8)
    gd = torch.clamp(gd, -200, 200)
    gd = (gd - gd.mean()) / (gd.std() + 1e-8)
    return gd.unsqueeze(0)

def extract_features(wav):
    mel  = torch.log1p(mel_transform(wav))
    lfcc = lfcc_transform(wav)
    gd   = compute_group_delay(wav)
    T_min = min(mel.shape[-1], lfcc.shape[-1], gd.shape[-1])
    return mel[..., :T_min], lfcc[..., :T_min], gd[..., :T_min]

class AudioDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav, sr = torchaudio.load(path)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
        else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
        mel, lfcc, gd = extract_features(wav)
        return mel, lfcc, gd, label

def pad_collate(batch):
    mels, lfccs, gds, labels = zip(*batch)
    T = min(m.shape[-1] for m in mels)
    return (torch.stack([m[..., :T] for m in mels]),
            torch.stack([l[..., :T] for l in lfccs]),
            torch.stack([g[..., :T] for g in gds]),
            torch.tensor(labels))

# ── Model ────────────────────────────────────────────────────────────────────
class StreamCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
    def forward(self, x): return self.net(x).squeeze(-1).squeeze(-1)

class LightAudioNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_cnn  = StreamCNN()
        self.lfcc_cnn = StreamCNN()
        self.gd_cnn   = StreamCNN()
        self.classifier = nn.Sequential(
            nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
    def forward(self, mel, lfcc, gd):
        feats = torch.cat([self.mel_cnn(mel), self.lfcc_cnn(lfcc), self.gd_cnn(gd)], dim=-1)
        return self.classifier(feats)

# ── Train / Eval ─────────────────────────────────────────────────────────────
def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return round((fpr[idx] + fnr[idx]) / 2 * 100, 4)

def run_epoch(model, loader, optimizer=None, is_train=True):
    model.train(is_train)
    criterion = nn.CrossEntropyLoss()
    all_scores, all_labels, total_loss = [], [], 0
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
    acc = np.mean((np.array(all_scores) > 0.5).astype(int) == np.array(all_labels)) * 100
    return total_loss / len(loader), auc, eer, acc

def train_one_seed(seed, train_loader, val_loader, test_loader):
    print(f"\n{'─'*50}  SEED {seed}  {'─'*50}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LightAudioNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_eer, patience_count = 100.0, 0
    ckpt = os.path.join(OUT_DIR, f"best_seed{seed}.pth")

    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, train_loader, optimizer, is_train=True)
        _, val_auc, val_eer, _ = run_epoch(model, val_loader, is_train=False)
        scheduler.step()
        if epoch % 10 == 0 or val_eer < best_eer:
            print(f"  Epoch {epoch:3d} | Val AUC {val_auc:.4f} | Val EER {val_eer:.2f}%")
        if val_eer < best_eer:
            best_eer = val_eer
            torch.save(model.state_dict(), ckpt)
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  Early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(ckpt))
    _, test_auc, test_eer, test_acc = run_epoch(model, test_loader, is_train=False)
    print(f"  → Seed {seed}: AUC={test_auc:.4f}  EER={test_eer:.2f}%  Acc={test_acc:.2f}%")
    return {"seed": seed, "auc": test_auc, "eer": test_eer, "acc": test_acc}

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    train_s = load_protocol(TRAIN_TSV, TRAIN_PROTO)
    val_s   = load_protocol(VAL_TSV,   VAL_PROTO)
    test_s  = load_protocol(TEST_TSV,  TEST_PROTO)

    kw = dict(batch_size=BATCH_SIZE, collate_fn=pad_collate, num_workers=4)
    train_loader = DataLoader(AudioDataset(train_s), shuffle=True,  **kw)
    val_loader   = DataLoader(AudioDataset(val_s),   shuffle=False, **kw)
    test_loader  = DataLoader(AudioDataset(test_s),  shuffle=False, **kw)

    results = []
    for seed in SEEDS:
        r = train_one_seed(seed, train_loader, val_loader, test_loader)
        results.append(r)

    aucs = [r["auc"] for r in results]
    eers = [r["eer"] for r in results]
    accs = [r["acc"] for r in results]

    summary = {
        "seeds": SEEDS,
        "per_seed": results,
        "auc_mean": float(np.mean(aucs)),
        "auc_std":  float(np.std(aucs)),
        "eer_mean": float(np.mean(eers)),
        "eer_std":  float(np.std(eers)),
        "acc_mean": float(np.mean(accs)),
        "acc_std":  float(np.std(accs)),
    }

    out_json = os.path.join(OUT_DIR, "multiseed_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"LightAudioNet (Mel+LFCC+GD) — 3-seed summary")
    print(f"{'='*60}")
    for r in results:
        print(f"  Seed {r['seed']:3d}: AUC={r['auc']:.4f}  EER={r['eer']:.2f}%  Acc={r['acc']:.2f}%")
    print(f"{'─'*60}")
    print(f"  Mean:  AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f}  "
          f"EER={np.mean(eers):.2f}±{np.std(eers):.2f}%  "
          f"Acc={np.mean(accs):.2f}±{np.std(accs):.2f}%")
    print(f"{'='*60}")
    print(f"\nResults saved → {out_json}")

if __name__ == "__main__":
    main()
