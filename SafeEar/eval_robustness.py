"""
Robustness Evaluation: SafeEar under Real-World Degradations
=============================================================
Tests SafeEar performance under:
  - MP3 compression (32, 64, 128 kbps)
  - Additive white noise (SNR 5, 10, 20 dB)
  - Phone quality (8kHz downsampling + upsample)

Novelty: Shows that HuBERT-based features degrade under compression,
motivating the need for a robust spectral (MelCNN) complement.

Usage:
    cd /media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar
    conda activate safeear_official
    python eval_robustness.py
"""

import os
import io
import sys
import subprocess
import tempfile
import numpy as np
import torch
import torchaudio
import hydra
from omegaconf import OmegaConf
from pathlib import Path
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ─────────────────────────────────────────────────────────────────────
CKPT_PATH   = "Exps/TalkVid/checkpoints/epoch=23-val_eer=0.0000.ckpt"
CONF_DIR    = "config/train_talkvid.yaml"
TEST_TSV    = "datas/TalkVid/test.tsv"
TEST_PROTO  = "datas/TalkVid/test.txt"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/results/robustness"
SAMPLE_RATE = 16000
MAX_LEN     = 64600
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load test file list and labels ─────────────────────────────────────────────
def load_test_set():
    with open(TEST_TSV) as f:
        lines = f.read().strip().split("\n")
    audio_dir = lines[0]
    files = [os.path.join(audio_dir, l) for l in lines[1:] if l]

    labels = {}
    with open(TEST_PROTO) as f:
        for line in f:
            parts = line.strip().split()
            clip_id, label = parts[1], parts[4]
            labels[clip_id] = 0 if label == "bonafide" else 1

    samples = []
    for fpath in files:
        stem = Path(fpath).stem
        if stem in labels:
            samples.append((fpath, labels[stem]))
    print(f"Test set: {len(samples)} samples")
    return samples

# ── Degradation functions ───────────────────────────────────────────────────────
def load_audio(path):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if wav.shape[1] > MAX_LEN:
        wav = wav[:, :MAX_LEN]
    else:
        wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
    return wav  # (1, T)

def apply_mp3(wav, bitrate_kbps):
    """Encode to MP3 then decode back using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
        torchaudio.save(tmp_in.name, wav, SAMPLE_RATE)
        tmp_in_name = tmp_in.name
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
        tmp_mp3_name = tmp_mp3.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
        tmp_out_name = tmp_out.name

    subprocess.run([
        "ffmpeg", "-y", "-i", tmp_in_name,
        "-b:a", f"{bitrate_kbps}k", tmp_mp3_name,
        "-hide_banner", "-loglevel", "error"
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-i", tmp_mp3_name, tmp_out_name,
        "-hide_banner", "-loglevel", "error"
    ], check=True)

    wav_deg, sr = torchaudio.load(tmp_out_name)
    if sr != SAMPLE_RATE:
        wav_deg = torchaudio.functional.resample(wav_deg, sr, SAMPLE_RATE)
    for f in [tmp_in_name, tmp_mp3_name, tmp_out_name]:
        os.unlink(f)

    # match length
    if wav_deg.shape[1] > MAX_LEN:
        wav_deg = wav_deg[:, :MAX_LEN]
    else:
        wav_deg = torch.nn.functional.pad(wav_deg, (0, MAX_LEN - wav_deg.shape[1]))
    return wav_deg

def apply_noise(wav, snr_db):
    """Add white Gaussian noise at given SNR."""
    signal_power = wav.pow(2).mean()
    noise = torch.randn_like(wav)
    noise_power = noise.pow(2).mean()
    snr_linear = 10 ** (snr_db / 10.0)
    noise = noise * torch.sqrt(signal_power / (noise_power * snr_linear + 1e-8))
    return wav + noise

def apply_phone(wav):
    """Simulate phone quality: downsample to 8kHz then back to 16kHz."""
    wav_8k = torchaudio.functional.resample(wav, SAMPLE_RATE, 8000)
    wav_16k = torchaudio.functional.resample(wav_8k, 8000, SAMPLE_RATE)
    if wav_16k.shape[1] > MAX_LEN:
        wav_16k = wav_16k[:, :MAX_LEN]
    else:
        wav_16k = torch.nn.functional.pad(wav_16k, (0, MAX_LEN - wav_16k.shape[1]))
    return wav_16k

# ── Load SafeEar model ──────────────────────────────────────────────────────────
def load_model():
    cfg = OmegaConf.load(CONF_DIR)
    decouple_model = hydra.utils.instantiate(cfg.decouple_model)
    decouple_model.load_state_dict(torch.load(cfg.speechtokenizer_path, map_location="cpu"))
    detect_model = hydra.utils.instantiate(cfg.detect_model)

    from safeear.trainer.safeear_trainer import SafeEarTrainer
    system = SafeEarTrainer.load_from_checkpoint(
        CKPT_PATH,
        decouple_model=decouple_model,
        detect_model=detect_model,
        lr_raw_former=cfg.system.lr_raw_former,
        save_score_path=cfg.system.save_score_path,
        map_location="cpu"
    )
    system.eval()
    system.to(device)
    print("Model loaded.")
    return system

# ── Inference on one batch of degraded audio ────────────────────────────────────
@torch.no_grad()
def run_inference(system, samples, degradation_fn):
    scores, labels = [], []
    for fpath, label in samples:
        wav = load_audio(fpath)
        wav = degradation_fn(wav)
        wav = wav.to(device)

        with torch.no_grad():
            system.decouple_model.eval()
            _, _, _, acoustic_tokens = system.decouple_model(wav.unsqueeze(0), layers=[0,1,2,3,4,5,6,7])
            logits, _ = system.detect_model(acoustic_tokens)
            score = torch.softmax(logits, dim=-1)[0, 0].item()  # real-class prob

        scores.append(score)
        labels.append(label)

    return np.array(scores), np.array(labels)

# ── EER computation ─────────────────────────────────────────────────────────────
def compute_eer(scores, labels):
    real_scores = scores[labels == 0]
    fake_scores = scores[labels == 1]

    fpr, tpr, _ = roc_curve(labels, 1 - scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2 * 100
    return round(eer, 2)

# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    samples = load_test_set()
    system  = load_model()

    conditions = {
        "Clean":          lambda w: w,
        "MP3 128kbps":    lambda w: apply_mp3(w, 128),
        "MP3 64kbps":     lambda w: apply_mp3(w, 64),
        "MP3 32kbps":     lambda w: apply_mp3(w, 32),
        "Noise SNR 20dB": lambda w: apply_noise(w, 20),
        "Noise SNR 10dB": lambda w: apply_noise(w, 10),
        "Noise SNR 5dB":  lambda w: apply_noise(w, 5),
        "Phone (8kHz)":   lambda w: apply_phone(w),
    }

    results = {}
    for name, fn in conditions.items():
        print(f"Evaluating: {name} ...", end=" ", flush=True)
        scores, labels = run_inference(system, samples, fn)
        eer = compute_eer(scores, labels)
        results[name] = eer
        print(f"EER = {eer:.2f}%")

    # ── Print table ──────────────────────────────────────────────────────────────
    print("\n" + "="*45)
    print(f"{'Condition':<20} {'SafeEar EER':>12}")
    print("="*45)
    for name, eer in results.items():
        print(f"{name:<20} {eer:>11.2f}%")
    print("="*45)

    # ── Plot ─────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#00c8a0" if v == results["Clean"] else "#e05c5c" for v in results.values()]
    bars = ax.bar(results.keys(), results.values(), color=colors, edgecolor="white", linewidth=0.5)
    for bar, eer in zip(bars, results.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{eer:.1f}%", ha="center", va="bottom", fontsize=9, color="white")
    ax.set_ylabel("EER (%) ↓", color="white")
    ax.set_title("SafeEar Robustness Under Real-World Degradations", color="white", fontsize=13)
    ax.set_faceground = "#1a1a2e"
    plt.xticks(rotation=20, ha="right", color="white")
    plt.yticks(color="white")
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.spines[:].set_color("#444")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "robustness_safeear.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")

if __name__ == "__main__":
    main()
