"""
Cross-Generator Generalization Test
======================================
Tests whether LightAudioNet (trained on XTTS v2 fakes) generalises to
XTTS v1.1 — a different model checkpoint trained on different data with
different acoustic characteristics from v2.

Pipeline:
  1. ASR: Whisper transcribes real test clips  → transcripts
  2. TTS: XTTS v1.1 synthesises each transcript → v1.1 fakes
  3. Eval: Trained LightAudioNet scores both real clips and v1.1 fakes

Usage:
    cd /media/krishna/.../talkvideos/SafeEar
    conda run -n safeear_official python ../audio/cross_generator.py

Outputs:
  results/cross_generator/
    yourtts_fakes/         — synthesised .wav files
    cross_generator_results.json
    cross_generator_report.txt
"""

import os, sys, json, pathlib, csv, shutil, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn

# YourTTS uses weight_norm from parametrizations (added in PyTorch 2.1+).
# Patch it to the classic location for PyTorch 2.0.x compatibility.
if not hasattr(torch.nn.utils.parametrizations, "weight_norm"):
    torch.nn.utils.parametrizations.weight_norm = torch.nn.utils.weight_norm
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

# ── Config ──────────────────────────────────────────────────────────────────
TEST_TSV    = "datas/TalkVid/test.tsv"
TEST_TXT    = "datas/TalkVid/test.txt"
MANIFEST    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/dataset/manifest.csv"
MODEL_CKPT  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/ablation_audio/best_Mel_+_LFCC_+_GD.pth"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/cross_generator"
FAKE_DIR    = os.path.join(OUT_DIR, "yourtts_fakes")

SAMPLE_RATE = 16000
MAX_LEN     = 64600
N_FFT       = 512
HOP         = 160

os.makedirs(FAKE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load test protocol ───────────────────────────────────────────────────────
def load_protocol(tsv_path, txt_path):
    with open(tsv_path) as f:
        lines = f.read().strip().split("\n")
    audio_dir = lines[0]
    files = {pathlib.Path(l).stem: os.path.join(audio_dir, l) for l in lines[1:] if l}
    real_clips, fake_clips = [], []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            clip_id, label = parts[1], parts[4]
            if clip_id in files:
                if label == "bonafide":
                    real_clips.append((clip_id, files[clip_id]))
                else:
                    fake_clips.append((clip_id, files[clip_id]))
    return real_clips, fake_clips

real_clips, _ = load_protocol(TEST_TSV, TEST_TXT)
print(f"Real test clips: {len(real_clips)}")

# ── Load manifest transcripts ─────────────────────────────────────────────────
manifest_transcripts = {}
with open(MANIFEST) as f:
    for row in csv.DictReader(f):
        if row["transcript"].strip():
            # normalise key: strip real_video / fake_video prefix
            key = row["clip_id"].replace("-scene", "_scene")
            manifest_transcripts[key] = row["transcript"].strip()
            manifest_transcripts[row["clip_id"]] = row["transcript"].strip()

def get_manifest_transcript(clip_id):
    # try direct match and a few normalised forms
    for k in [clip_id,
              clip_id.replace("real_video", ""),
              clip_id.replace("real_video", "video"),
              clip_id.replace("_scene", "-scene")]:
        if k in manifest_transcripts:
            return manifest_transcripts[k]
    return None

# ── Step 1: ASR with Whisper ─────────────────────────────────────────────────
print("\n[Step 1] Transcribing real clips with Whisper …")
import whisper
whisper_model = whisper.load_model("base")

transcripts = {}   # clip_id → transcript string
for clip_id, audio_path in real_clips:
    t = get_manifest_transcript(clip_id)
    if t:
        transcripts[clip_id] = t
        continue
    try:
        result = whisper_model.transcribe(audio_path, fp16=torch.cuda.is_available())
        transcripts[clip_id] = result["text"].strip()
    except Exception as e:
        print(f"  ASR failed for {clip_id}: {e}")
        transcripts[clip_id] = "hello world"   # fallback

# filter: need non-empty transcripts
valid_clips = [(cid, path) for cid, path in real_clips
               if transcripts.get(cid, "").strip()]
print(f"  Clips with transcripts: {len(valid_clips)} / {len(real_clips)}")

# ── Step 2: YourTTS synthesis ────────────────────────────────────────────────
print("\n[Step 2] Synthesising YourTTS fakes …")
from TTS.api import TTS as CoquiTTS

os.environ["COQUI_TOS_AGREED"] = "1"
tts = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v1.1",
               progress_bar=False, gpu=torch.cuda.is_available())

yourtts_pairs = []   # list of (real_path, fake_path, label_real=0, label_fake=1)

for clip_id, real_path in valid_clips:
    out_fake = os.path.join(FAKE_DIR, f"xttsv1_{clip_id}.wav")
    if not os.path.exists(out_fake):
        try:
            text = transcripts[clip_id]
            # use the real clip itself as the voice reference (voice clone attack)
            tts.tts_to_file(text=text,
                            speaker_wav=real_path,
                            language="en",
                            file_path=out_fake)
        except Exception as e:
            print(f"  YourTTS failed for {clip_id}: {e}")
            continue
    if os.path.exists(out_fake):
        yourtts_pairs.append((real_path, out_fake))

print(f"  YourTTS fakes generated: {len(yourtts_pairs)}")

if len(yourtts_pairs) == 0:
    print("No pairs generated — aborting.")
    sys.exit(1)

# ── Step 3: Feature extraction + model ───────────────────────────────────────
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

def load_wav_pad(path):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
    if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
    else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
    return wav

def extract_features(wav):
    mel  = torch.log1p(mel_transform(wav))
    lfcc = lfcc_transform(wav)
    gd   = compute_group_delay(wav)
    T_min = min(mel.shape[-1], lfcc.shape[-1], gd.shape[-1])
    return mel[..., :T_min], lfcc[..., :T_min], gd[..., :T_min]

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
            nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)
        )
    def forward(self, mel, lfcc, gd):
        return self.classifier(
            torch.cat([self.mel_cnn(mel), self.lfcc_cnn(lfcc), self.gd_cnn(gd)], dim=-1))

# load trained weights
model = LightAudioNet().to(device)
model.load_state_dict(torch.load(MODEL_CKPT, map_location=device))
model.eval()
print(f"\n[Step 3] Loaded model from {MODEL_CKPT}")

# ── Inference ─────────────────────────────────────────────────────────────────
def score_clip(path):
    wav = load_wav_pad(path).to(device)
    mel, lfcc, gd = extract_features(wav)
    mel, lfcc, gd = mel.unsqueeze(0), lfcc.unsqueeze(0), gd.unsqueeze(0)
    with torch.no_grad():
        logits = model(mel, lfcc, gd)
        prob_fake = torch.softmax(logits, dim=-1)[0, 1].item()
    return prob_fake

print("  Scoring clips …")
all_scores, all_labels = [], []

for real_path, fake_path in yourtts_pairs:
    try:
        all_scores.append(score_clip(real_path));  all_labels.append(0)
    except Exception as e:
        print(f"  Score failed (real) {real_path}: {e}")
    try:
        all_scores.append(score_clip(fake_path));  all_labels.append(1)
    except Exception as e:
        print(f"  Score failed (fake) {fake_path}: {e}")

all_scores = np.array(all_scores)
all_labels = np.array(all_labels)

# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return round((fpr[idx] + fnr[idx]) / 2 * 100, 2)

auc = roc_auc_score(all_labels, all_scores)
eer = compute_eer(all_scores, all_labels)
acc = np.mean((all_scores > 0.5).astype(int) == all_labels) * 100
n_real = int((all_labels == 0).sum())
n_fake = int((all_labels == 1).sum())

# ── Report ────────────────────────────────────────────────────────────────────
report = (
    f"Cross-Generator Generalization: XTTS v2 → XTTS v1.1\n"
    f"{'='*55}\n"
    f"Train generator : XTTS v2 (Coqui TTS)\n"
    f"Test generator  : XTTS v1.1 (different checkpoint, different training data)\n"
    f"Test clips      : {n_real} real + {n_fake} YourTTS fakes\n"
    f"{'─'*55}\n"
    f"AUC      : {auc:.4f}\n"
    f"EER      : {eer:.2f}%\n"
    f"Accuracy : {acc:.2f}%\n"
    f"{'='*55}\n"
)
print("\n" + report)

results = {"generator": "XTTS_v1.1", "n_real": n_real, "n_fake": n_fake,
           "auc": auc, "eer": eer, "acc": acc,
           "per_clip": [{"path": str(p), "score": float(s), "label": int(l)}
                         for p, s, l in zip(
                             [p for real, fake in yourtts_pairs for p in [real, fake]],
                             all_scores, all_labels)]}

json_path = os.path.join(OUT_DIR, "cross_generator_results.json")
txt_path  = os.path.join(OUT_DIR, "cross_generator_report.txt")
with open(json_path, "w") as f: json.dump(results, f, indent=2)
with open(txt_path,  "w") as f: f.write(report)

print(f"Results → {json_path}")
print(f"Report  → {txt_path}")
