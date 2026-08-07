"""
GD Visualization — Single-Column Version for IEEE Paper
========================================================
Layout (4 rows × 2 cols):
  Row 0: Real |GD|  |  Fake |GD|
  Row 1: Real Mel   |  Fake Mel
  Row 2: ΔGD (full width)
  Row 3: Temporal spike profile (full width)
Output: figures/gd_viz_singlecol.png  (3.5 in wide, 300 dpi)
"""

import os, pathlib
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ── Config ────────────────────────────────────────────────────────────────────
SAFEEAR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/SafeEar"
AUDIO_DIR   = os.path.join(SAFEEAR, "datas/TalkVid/audio/test")
OUT_PATH    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c1/talkvideos/figures/gd_viz_singlecol.png"
SAMPLE_RATE = 16000
MAX_LEN     = 64600
N_FFT       = 512
HOP         = 160

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
mel_tf = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=80)

def load_wav(path):
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
    if wav.shape[1] > MAX_LEN: wav = wav[:, :MAX_LEN]
    else: wav = torch.nn.functional.pad(wav, (0, MAX_LEN - wav.shape[1]))
    return wav

def compute_gd(wav):
    window = torch.hann_window(N_FFT)
    t_axis = torch.arange(wav.shape[-1], dtype=torch.float32)
    X  = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    Xt = torch.stft(wav.squeeze(0) * t_axis, n_fft=N_FFT, hop_length=HOP, window=window, return_complex=True)
    gd = torch.real(Xt * X.conj()) / (X.abs().pow(2) + 1e-8)
    gd = torch.clamp(gd, -200, 200)
    gd = (gd - gd.mean()) / (gd.std() + 1e-8)
    return gd.numpy()

def compute_mel(wav):
    return torch.log1p(mel_tf(wav)).squeeze(0).numpy()

# ── Aggregate ─────────────────────────────────────────────────────────────────
print("Loading test clips …")
real_gds, fake_gds = [], []
real_mels, fake_mels = [], []

for fpath in sorted(pathlib.Path(AUDIO_DIR).iterdir()):
    try:
        wav = load_wav(str(fpath))
        gd  = compute_gd(wav)
        mel = compute_mel(wav)
        T_min = min(gd.shape[1], mel.shape[1])
        gd, mel = gd[:, :T_min], mel[:, :T_min]
        if fpath.name.startswith("real"):
            real_gds.append(np.abs(gd)); real_mels.append(mel)
        else:
            fake_gds.append(np.abs(gd)); fake_mels.append(mel)
    except Exception as e:
        print(f"  skip {fpath.name}: {e}")

print(f"Real: {len(real_gds)}  Fake: {len(fake_gds)}")

T_all = min(min(g.shape[1] for g in real_gds), min(g.shape[1] for g in fake_gds))
real_gds  = [g[:, :T_all] for g in real_gds]
fake_gds  = [g[:, :T_all] for g in fake_gds]
real_mels = [m[:, :T_all] for m in real_mels]
fake_mels = [m[:, :T_all] for m in fake_mels]

avg_real_gd  = np.mean(real_gds, axis=0)
avg_fake_gd  = np.mean(fake_gds, axis=0)
diff_gd      = avg_fake_gd - avg_real_gd
avg_real_mel = np.mean(real_mels, axis=0)
avg_fake_mel = np.mean(fake_mels, axis=0)

spike_real = np.mean(np.stack(real_gds), axis=(0, 1))
spike_fake = np.mean(np.stack(fake_gds), axis=(0, 1))

t_sec  = T_all * HOP / SAMPLE_RATE
t_axis = np.linspace(0, t_sec, T_all)

ratio = avg_fake_gd.mean() / avg_real_gd.mean()
print(f"|GD| Ratio fake/real: {ratio:.2f}×")

# ── Plot ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        6,
    "axes.facecolor":   "white",
    "figure.facecolor": "white",
    "axes.edgecolor":   "#555555",
    "axes.linewidth":   0.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.labelsize":  5,
    "ytick.labelsize":  5,
})

# Single column: 3.5 in wide
fig = plt.figure(figsize=(3.5, 7.2), facecolor="white")

gs = gridspec.GridSpec(
    4, 2, figure=fig,
    height_ratios=[1, 1, 0.85, 0.75],
    hspace=0.70, wspace=0.55,
    left=0.12, right=0.96, top=0.95, bottom=0.06
)

extent = [0, t_sec, 0, SAMPLE_RATE / 2 / 1000]
gd_vmax  = np.percentile(np.concatenate([avg_real_gd.ravel(), avg_fake_gd.ravel()]), 98)
mel_vmax = np.percentile(np.concatenate([avg_real_mel.ravel(), avg_fake_mel.ravel()]), 98)
diff_vlim = np.percentile(np.abs(diff_gd), 98)

COL_R = "#2e7d32"   # dark green for real
COL_F = "#c62828"   # dark red for fake

def slim_cbar(ax, im, fmt="%.2f"):
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="5%", pad=0.03)
    cb  = plt.colorbar(im, cax=cax, format=fmt)
    cb.ax.tick_params(labelsize=4.5, length=2)
    return cb

# ── Row 0: GD maps ────────────────────────────────────────────────────────────
for col, (data, label, col_color) in enumerate([
        (avg_real_gd, "Real (bonafide)", COL_R),
        (avg_fake_gd, "XTTS v2 (spoof)", COL_F)]):
    ax = fig.add_subplot(gs[0, col])
    im = ax.imshow(data, aspect="auto", origin="lower", cmap="hot",
                   vmin=0, vmax=gd_vmax, extent=extent)
    slim_cbar(ax, im)
    ax.set_title(label, color=col_color, fontsize=5.5, fontweight="bold", pad=2)
    ax.set_xlabel("Time (s)", fontsize=5)
    ax.set_ylabel("Freq (kHz)", fontsize=5)
    if col == 0:
        ax.text(-0.35, 0.5, "Mean |GD|", transform=ax.transAxes,
                fontsize=5.5, fontweight="bold", rotation=90, va="center", ha="center",
                color="#333333")

# ── Row 1: Mel maps ───────────────────────────────────────────────────────────
for col, data in enumerate([avg_real_mel, avg_fake_mel]):
    ax = fig.add_subplot(gs[1, col])
    im = ax.imshow(data, aspect="auto", origin="lower", cmap="inferno",
                   vmin=0, vmax=mel_vmax, extent=extent)
    slim_cbar(ax, im)
    ax.set_xlabel("Time (s)", fontsize=5)
    ax.set_ylabel("Freq (kHz)", fontsize=5)
    if col == 0:
        ax.text(-0.35, 0.5, "Log-Mel", transform=ax.transAxes,
                fontsize=5.5, fontweight="bold", rotation=90, va="center", ha="center",
                color="#333333")

# ── Row 2: ΔGD difference map (full width) ───────────────────────────────────
ax_diff = fig.add_subplot(gs[2, :])
im = ax_diff.imshow(diff_gd, aspect="auto", origin="lower", cmap="RdBu_r",
                    vmin=-diff_vlim, vmax=diff_vlim, extent=extent)
slim_cbar(ax_diff, im, fmt="%.2f")
ax_diff.set_title(f"Δ|GD| = Fake − Real  (fake is {ratio:.2f}× higher on average)",
                  fontsize=5.5, pad=2, color="#333333")
ax_diff.set_xlabel("Time (s)", fontsize=5)
ax_diff.set_ylabel("Freq (kHz)", fontsize=5)
ax_diff.text(0.01, 0.92, "red = higher in fakes", transform=ax_diff.transAxes,
             color="#b71c1c", fontsize=4.5, va="top")

# ── Row 3: Temporal spike profile ────────────────────────────────────────────
ax_sp = fig.add_subplot(gs[3, :])
ax_sp.fill_between(t_axis, spike_real, alpha=0.45, color=COL_R, label="Real")
ax_sp.fill_between(t_axis, spike_fake, alpha=0.45, color=COL_F, label="XTTS v2")
ax_sp.plot(t_axis, spike_real, color=COL_R, lw=0.7)
ax_sp.plot(t_axis, spike_fake, color=COL_F, lw=0.7)
ax_sp.set_xlabel("Time (s)", fontsize=5)
ax_sp.set_ylabel("Mean |GD|\n(freq. avg.)", fontsize=5)
ax_sp.set_title("Temporal GD Spike Profile", fontsize=5.5, pad=2, color="#333333")
ax_sp.legend(fontsize=4.5, framealpha=0.4, loc="upper right",
             handlelength=1.2, handletextpad=0.4)
ax_sp.set_xlim(0, t_sec)

fig.suptitle(
    "Population-Level Features: Real Speech vs. XTTS v2 Clones\n"
    f"(avg. over {len(real_gds)} real + {len(fake_gds)} fake clips)",
    fontsize=6, fontweight="bold", y=0.99, color="#111111"
)

plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {OUT_PATH}")
