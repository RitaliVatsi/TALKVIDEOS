"""
Eval-only verification of saved ablation checkpoints.
Loads each best_*.pth and re-scores the test set to confirm paper numbers.
"""
import os, pathlib
import numpy as np
import torch, torch.nn as nn
import torchaudio, torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

CKPT_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/ablation_audio"
TEST_TSV   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.tsv"
TEST_PROTO = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.txt"

SAMPLE_RATE = 16000; MAX_LEN = 64600; N_FFT = 512; HOP = 160
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mel_transform  = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=80)
lfcc_transform = T.LFCC(sample_rate=SAMPLE_RATE, n_filter=40, n_lfcc=40,
                         speckwargs={"n_fft": N_FFT, "hop_length": HOP, "center": False})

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

def compute_group_delay(wav):
    window = torch.hann_window(N_FFT).to(wav.device)
    t_axis = torch.arange(wav.shape[-1], dtype=torch.float32, device=wav.device)
    X  = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    Xt = torch.stft(wav.squeeze(0) * t_axis, n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    gd = torch.real(Xt * X.conj()) / (X.abs().pow(2) + 1e-8)
    gd = torch.clamp(gd, -200, 200)
    return ((gd - gd.mean()) / (gd.std() + 1e-8)).unsqueeze(0)

def extract_features(wav):
    mel  = torch.log1p(mel_transform(wav))
    lfcc = lfcc_transform(wav)
    gd   = compute_group_delay(wav)
    T_min = min(mel.shape[-1], lfcc.shape[-1], gd.shape[-1])
    return mel[..., :T_min], lfcc[..., :T_min], gd[..., :T_min]

class AudioDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav, sr = torchaudio.load(path)
        if sr != SAMPLE_RATE: wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
        else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
        return extract_features(wav), label

def pad_collate(batch):
    feats, labels = zip(*batch)
    mels, lfccs, gds = zip(*feats)
    T = min(m.shape[-1] for m in mels)
    return (torch.stack([m[..., :T] for m in mels]),
            torch.stack([l[..., :T] for l in lfccs]),
            torch.stack([g[..., :T] for g in gds]),
            torch.tensor(labels))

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

class AblationModel(nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.streams = streams
        self.cnns = nn.ModuleDict({s: StreamCNN() for s in streams})
        self.classifier = nn.Sequential(
            nn.Linear(128 * len(streams), 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
    def forward(self, mel, lfcc, gd):
        inputs = {"mel": mel, "lfcc": lfcc, "gd": gd}
        return self.classifier(torch.cat([self.cnns[s](inputs[s]) for s in self.streams], dim=-1))

def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return round((fpr[idx] + fnr[idx]) / 2 * 100, 2)

def eval_checkpoint(name, streams, ckpt_path, loader):
    model = AblationModel(streams).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    all_scores, all_labels = [], []
    with torch.no_grad():
        for mel, lfcc, gd, labels in loader:
            mel, lfcc, gd = mel.to(device), lfcc.to(device), gd.to(device)
            probs = torch.softmax(model(mel, lfcc, gd), dim=-1)[:, 1].cpu().numpy()
            all_scores.extend(probs); all_labels.extend(labels.numpy())
    sc = np.array(all_scores); lb = np.array(all_labels)
    auc = roc_auc_score(lb, sc)
    eer = compute_eer(sc, lb)
    acc = np.mean((sc > 0.5).astype(int) == lb) * 100
    return auc, eer, acc

# ── Run ──────────────────────────────────────────────────────────────────────
test_s  = load_protocol(TEST_TSV, TEST_PROTO)
loader  = DataLoader(AudioDataset(test_s), batch_size=16, collate_fn=pad_collate,
                     shuffle=False, num_workers=4)
print(f"Test samples: {len(test_s)}  (real={sum(1 for _,l in test_s if l==0)}, fake={sum(1 for _,l in test_s if l==1)})\n")

variants = [
    ("Mel only",        ["mel"],              "best_Mel_only.pth"),
    ("LFCC only",       ["lfcc"],             "best_LFCC_only.pth"),
    ("Group Delay only",["gd"],               "best_Group_Delay_only.pth"),
    ("Mel + LFCC",      ["mel", "lfcc"],      "best_Mel_+_LFCC.pth"),
    ("Mel + GD",        ["mel", "gd"],        "best_Mel_+_GD.pth"),
    ("LFCC + GD",       ["lfcc", "gd"],       "best_LFCC_+_GD.pth"),
    ("Mel + LFCC + GD", ["mel", "lfcc", "gd"],"best_Mel_+_LFCC_+_GD.pth"),
]

print(f"{'Variant':<22} {'AUC':>8} {'EER':>8} {'Acc':>9}   Paper claim")
print("="*72)
paper = {
    "Mel only":         (0.9779,  2.53, 96.25),
    "LFCC only":        (0.9659,  3.66, 92.50),
    "Group Delay only": (0.8996, 18.81, 78.75),
    "Mel + LFCC":       (0.9817,  1.14, 77.50),
    "Mel + GD":         (0.9931,  7.58, 80.00),
    "LFCC + GD":        (0.9848,  1.14, 97.50),
    "Mel + LFCC + GD":  (0.9912,  1.14, 91.25),
}
for name, streams, ckpt in variants:
    path = os.path.join(CKPT_DIR, ckpt)
    auc, eer, acc = eval_checkpoint(name, streams, path, loader)
    pa, pe, pca = paper[name]
    match = "OK" if abs(auc-pa)<0.002 and abs(eer-pe)<0.1 and abs(acc-pca)<1.5 else "MISMATCH"
    print(f"{name:<22} {auc:>8.4f} {eer:>7.2f}% {acc:>8.2f}%   [{match}] paper=({pa:.4f},{pe:.2f}%,{pca:.2f}%)")
