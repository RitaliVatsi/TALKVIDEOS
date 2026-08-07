"""
Bootstrap 95% CI for AUC and EER on the full model (Mel+LFCC+GD).
Re-uses the saved best checkpoint from the ablation run.
"""
import os, pathlib
import numpy as np
import torch, torch.nn as nn
import torchaudio, torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

CKPT = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/ablation_audio/best_Mel_+_LFCC_+_GD.pth"
TEST_TSV   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.tsv"
TEST_PROTO = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar/datas/TalkVid/test.txt"

SAMPLE_RATE = 16000; MAX_LEN = 64600; N_FFT = 512; HOP = 160
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mel_tf  = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=80)
lfcc_tf = T.LFCC(sample_rate=SAMPLE_RATE, n_filter=40, n_lfcc=40,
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

def compute_gd(wav):
    win = torch.hann_window(N_FFT).to(wav.device)
    t   = torch.arange(wav.shape[-1], dtype=torch.float32, device=wav.device)
    X   = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True)
    Xt  = torch.stft(wav.squeeze(0)*t, n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True)
    gd  = torch.real(Xt*X.conj()) / (X.abs().pow(2)+1e-8)
    gd  = torch.clamp(gd, -200, 200)
    return ((gd-gd.mean())/(gd.std()+1e-8)).unsqueeze(0)

def extract(wav):
    mel = torch.log1p(mel_tf(wav))
    lfcc = lfcc_tf(wav)
    gd   = compute_gd(wav)
    T_ = min(mel.shape[-1], lfcc.shape[-1], gd.shape[-1])
    return mel[..., :T_], lfcc[..., :T_], gd[..., :T_]

class DS(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav, sr = torchaudio.load(path)
        if sr != SAMPLE_RATE: wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
        else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
        return extract(wav), label

def pad_collate(batch):
    feats, labels = zip(*batch)
    mels, lfccs, gds = zip(*feats)
    T_ = min(m.shape[-1] for m in mels)
    return (torch.stack([m[..., :T_] for m in mels]),
            torch.stack([l[..., :T_] for l in lfccs]),
            torch.stack([g[..., :T_] for g in gds]),
            torch.tensor(labels))

class StreamCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)))
    def forward(self, x): return self.net(x).squeeze(-1).squeeze(-1)

class LAN(nn.Module):
    def __init__(self, streams=("mel","lfcc","gd")):
        super().__init__()
        self.streams = list(streams)
        self.cnns = nn.ModuleDict({s: StreamCNN() for s in self.streams})
        self.classifier = nn.Sequential(
            nn.Linear(128*len(self.streams),256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,2))
    def forward(self, mel, lfcc, gd):
        inp = {"mel":mel,"lfcc":lfcc,"gd":gd}
        return self.classifier(torch.cat([self.cnns[s](inp[s]) for s in self.streams],dim=-1))

def eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return (fpr[idx] + fnr[idx]) / 2 * 100

# ── Load model + collect scores ───────────────────────────────────────────────
model = LAN().to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

test_s = load_protocol(TEST_TSV, TEST_PROTO)
loader = DataLoader(DS(test_s), batch_size=16, collate_fn=pad_collate, shuffle=False, num_workers=4)

all_scores, all_labels = [], []
with torch.no_grad():
    for mel, lfcc, gd, labels in loader:
        mel, lfcc, gd = mel.to(device), lfcc.to(device), gd.to(device)
        probs = torch.softmax(model(mel, lfcc, gd), dim=-1)[:, 1].cpu().numpy()
        all_scores.extend(probs); all_labels.extend(labels.numpy())

scores = np.array(all_scores); labels = np.array(all_labels)
n = len(scores)
print(f"Test set: {n} clips  (real={int((labels==0).sum())}, fake={int((labels==1).sum())})")
print(f"Point estimate  AUC={roc_auc_score(labels,scores):.4f}  EER={eer(scores,labels):.2f}%\n")

# ── Bootstrap ─────────────────────────────────────────────────────────────────
rng = np.random.default_rng(0)
B = 10000
boot_auc, boot_eer = [], []
for _ in range(B):
    idx = rng.integers(0, n, size=n)
    bs, bl = scores[idx], labels[idx]
    if bl.sum() == 0 or bl.sum() == n: continue
    boot_auc.append(roc_auc_score(bl, bs))
    boot_eer.append(eer(bs, bl))

boot_auc = np.array(boot_auc); boot_eer = np.array(boot_eer)
print(f"Bootstrap 95% CI (n={B} resamplings):")
print(f"  AUC : {np.percentile(boot_auc,2.5):.4f} – {np.percentile(boot_auc,97.5):.4f}")
print(f"  EER : {np.percentile(boot_eer,2.5):.2f}% – {np.percentile(boot_eer,97.5):.2f}%")
print(f"  Acc : n/a from bootstrap (threshold-dependent)")
print(f"\nMinimum possible EER step (no interpolation):")
print(f"  1/n_real = {1/int((labels==0).sum())*100:.2f}%,  1/n_fake = {1/int((labels==1).sum())*100:.2f}%")
