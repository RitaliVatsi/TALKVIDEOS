"""
GD Visualization for Paper Figure — Population-Level Averages
==============================================================
Shows mean |GD| and mean Mel maps averaged across all test clips,
revealing systematic XTTS artifacts invisible in individual clips.

Layout (2-row × 3-col):
  Col 1: Mean |Modified GD|  (real / fake)
  Col 2: Mean Log-Mel        (real / fake)
  Col 3: Difference maps     (fake − real, signed)

Plus a temporal spike-density profile below.
Output: figures/gd_visualization.png
"""

import os, pathlib
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ── Config ──────────────────────────────────────────────────────────────────
SAFEEAR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar"
AUDIO_DIR   = os.path.join(SAFEEAR, "datas/TalkVid/audio/test")
OUT_PATH    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/figures/gd_visualization.png"
SAMPLE_RATE = 16000
MAX_LEN     = 64600
N_FFT       = 512
HOP         = 160

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
mel_tf = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=80)

# ── Feature extraction ───────────────────────────────────────────────────────
def load_wav(path):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
    if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
    else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
    return wav

def compute_gd_zscore(wav):
    """Z-score normalised group delay — exactly what the model sees."""
    window = torch.hann_window(N_FFT)
    t_axis = torch.arange(wav.shape[-1], dtype=torch.float32)
    X  = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP,
                    window=window, return_complex=True)
    Xt = torch.stft(wav.squeeze(0) * t_axis, n_fft=N_FFT, hop_length=HOP,
                    window=window, return_complex=True)
    gd = torch.real(Xt * X.conj()) / (X.abs().pow(2) + 1e-8)
    gd = torch.clamp(gd, -200, 200)
    gd = (gd - gd.mean()) / (gd.std() + 1e-8)
    return gd.numpy()  # (F, T)

def compute_mel(wav):
    return torch.log1p(mel_tf(wav)).squeeze(0).numpy()  # (80, T)

# ── Aggregate over test set ───────────────────────────────────────────────────
print("Loading test clips …")
real_gds, fake_gds = [], []
real_mels, fake_mels = [], []

for fpath in sorted(pathlib.Path(AUDIO_DIR).iterdir()):
    try:
        wav = load_wav(str(fpath))
        gd  = compute_gd_zscore(wav)
        mel = compute_mel(wav)
        T_min = min(gd.shape[1], mel.shape[1])
        gd, mel = gd[:, :T_min], mel[:, :T_min]
        if fpath.name.startswith("real"):
            real_gds.append(np.abs(gd)); real_mels.append(mel)
        else:
            fake_gds.append(np.abs(gd)); fake_mels.append(mel)
    except Exception as e:
        print(f"  skip {fpath.name}: {e}")

print(f"Real: {len(real_gds)} clips  |  Fake: {len(fake_gds)} clips")

# align time axis (take minimum T across all clips)
T_all  = min(min(g.shape[1] for g in real_gds), min(g.shape[1] for g in fake_gds))
real_gds  = [g[:, :T_all] for g in real_gds]
fake_gds  = [g[:, :T_all] for g in fake_gds]
real_mels = [m[:, :T_all] for m in real_mels]
fake_mels = [m[:, :T_all] for m in fake_mels]

avg_real_gd  = np.mean(real_gds, axis=0)   # (F, T)
avg_fake_gd  = np.mean(fake_gds, axis=0)
diff_gd      = avg_fake_gd - avg_real_gd

avg_real_mel = np.mean(real_mels, axis=0)
avg_fake_mel = np.mean(fake_mels, axis=0)
diff_mel     = avg_fake_mel - avg_real_mel

# temporal spike profile: per-frame mean |GD| across all frequencies
spike_real = np.mean(np.concatenate([g[np.newaxis] for g in real_gds], 0), axis=(0, 1))
spike_fake = np.mean(np.concatenate([g[np.newaxis] for g in fake_gds], 0), axis=(0, 1))

t_sec  = T_all * HOP / SAMPLE_RATE
t_axis = np.linspace(0, t_sec, T_all)

print(f"|GD| mean — Real: {avg_real_gd.mean():.4f}  Fake: {avg_fake_gd.mean():.4f}  "
      f"Ratio: {avg_fake_gd.mean()/avg_real_gd.mean():.2f}×")

# ── Plot ─────────────────────────────────────────────────────────────────────
BG = "white"
plt.rcParams.update({"axes.facecolor": BG, "figure.facecolor": BG,
                     "text.color": "#111111", "axes.labelcolor": "#111111",
                     "xtick.color": "#111111", "ytick.color": "#111111",
                     "axes.edgecolor": "#888888"})

fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor(BG)

# GridSpec: 3 rows (real, fake, spike profile) × 3 cols (GD, Mel, Diff)
from matplotlib.gridspec import GridSpec
gs = GridSpec(3, 3, figure=fig,
              height_ratios=[1, 1, 0.55],
              hspace=0.55, wspace=0.38,
              left=0.07, right=0.97, top=0.91, bottom=0.07)

freq_kHz = SAMPLE_RATE / 2 / 1000   # 8 kHz
extent_gd  = [0, t_sec, 0, SAMPLE_RATE / 2 / 1000]
extent_mel = [0, t_sec, 0, SAMPLE_RATE / 2 / 1000]

def add_cbar(ax, im):
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="3%", pad=0.04)
    cb = plt.colorbar(im, cax=cax)
    cb.ax.tick_params(colors="#111111", labelsize=6)
    cax.set_facecolor(BG)
    return cb

row_labels = ["Real Speech\n(bonafide avg.)", "XTTS v2 Clone\n(spoof avg.)"]
row_colors = ["#66bb6a", "#ef5350"]

# ── Row 0 & 1: GD maps ───────────────────────────────────────────────────────
gd_vmax = np.percentile(np.concatenate([avg_real_gd.ravel(), avg_fake_gd.ravel()]), 98)
for row, (avg_gd, rlabel, rcol) in enumerate(
        [(avg_real_gd, row_labels[0], row_colors[0]),
         (avg_fake_gd, row_labels[1], row_colors[1])]):

    ax = fig.add_subplot(gs[row, 0])
    im = ax.imshow(avg_gd, aspect="auto", origin="lower", cmap="hot",
                   vmin=0, vmax=gd_vmax, extent=extent_gd)
    add_cbar(ax, im)
    ax.set_ylabel(f"{rlabel}\nFreq (kHz)", color=rcol, fontsize=8, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=7.5)
    if row == 0:
        ax.set_title("Mean |Modified GD| (z-scored)", color="#111111", fontsize=9, pad=5)

# ── Row 0 & 1: Mel maps ──────────────────────────────────────────────────────
mel_vmax = max(avg_real_mel.max(), avg_fake_mel.max()) * 0.95
for row, avg_mel in enumerate([avg_real_mel, avg_fake_mel]):
    ax = fig.add_subplot(gs[row, 1])
    im = ax.imshow(avg_mel, aspect="auto", origin="lower", cmap="inferno",
                   vmin=0, vmax=mel_vmax, extent=extent_mel)
    add_cbar(ax, im)
    ax.set_ylabel("Freq (kHz)", fontsize=7.5)
    ax.set_xlabel("Time (s)", fontsize=7.5)
    if row == 0:
        ax.set_title("Mean Log-Mel Spectrogram", color="#111111", fontsize=9, pad=5)

# ── Row 0 & 1: Difference maps ───────────────────────────────────────────────
diff_gd_vlim  = np.percentile(np.abs(diff_gd), 98)
diff_mel_vlim = np.percentile(np.abs(diff_mel), 98)

for row, (diff, vlim, label) in enumerate(
        [(diff_gd,  diff_gd_vlim,  "Δ |GD| (Fake − Real)"),
         (diff_mel, diff_mel_vlim, "Δ Mel (Fake − Real)")]):
    ax = fig.add_subplot(gs[row, 2])
    im = ax.imshow(diff, aspect="auto", origin="lower", cmap="RdBu_r",
                   vmin=-vlim, vmax=vlim, extent=extent_gd)
    cb = add_cbar(ax, im)
    ax.set_ylabel("Freq (kHz)", fontsize=7.5)
    ax.set_xlabel("Time (s)", fontsize=7.5)
    if row == 0:
        ax.set_title("Difference Map (Fake − Real)", color="#111111", fontsize=9, pad=5)
    # mark sign: red = fake higher, blue = real higher
    ax.text(0.02, 0.96, "red = higher in fakes", transform=ax.transAxes,
            color="#c0392b", fontsize=6.5, va="top")

# ── Row 2: Temporal spike profile ────────────────────────────────────────────
ax_bot = fig.add_subplot(gs[2, :])
ax_bot.fill_between(t_axis, spike_real, alpha=0.55, color="#66bb6a", label="Real (bonafide)")
ax_bot.fill_between(t_axis, spike_fake, alpha=0.55, color="#ef5350", label="XTTS v2 (spoof)")
ax_bot.plot(t_axis, spike_real, color="#66bb6a", lw=0.8)
ax_bot.plot(t_axis, spike_fake, color="#ef5350", lw=0.8)
ax_bot.set_xlabel("Time (s)", fontsize=8.5)
ax_bot.set_ylabel("Mean |GD| across\nfrequency bins", fontsize=7.5)
ax_bot.set_title(
    f"Temporal GD Spike Density Profile  "
    f"(Fake avg = {avg_fake_gd.mean():.3f},  Real avg = {avg_real_gd.mean():.3f},  "
    f"Ratio = {avg_fake_gd.mean()/avg_real_gd.mean():.2f}×)",
    color="#111111", fontsize=9)
ax_bot.legend(fontsize=8, framealpha=0.3)
ax_bot.set_xlim(0, t_sec)

fig.suptitle(
    "Population-Level Feature Comparison: Real Speech vs. XTTS v2 Clones\n"
    "(averaged over 60 real and 62 fake test clips — modified GD captures "
    "phase artifacts invisible in the Mel spectrogram)",
    color="#111111", fontsize=10, fontweight="bold", y=0.98)

plt.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"\nSaved: {OUT_PATH}")
