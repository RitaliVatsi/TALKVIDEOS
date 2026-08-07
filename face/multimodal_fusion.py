"""
Multimodal Fusion: FakeFormer (Visual) + FakeFormerAudio (Audio)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Combines per-clip scores from both modalities:
    final_score = α × visual_score + (1-α) × audio_score

Reports Accuracy, AUC, EER for:
  - Visual only
  - Audio only
  - Fusion (α=0.5)
  - Best α sweep

Usage:
    conda activate safeear_official
    python multimodal_fusion.py
"""

import os
import sys
import random
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from collections import defaultdict
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
VISUAL_CKPT   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/fakeformer/best_model.pth"
SAFEEAR_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/SafeEar"
FACE_REAL_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FACE_FAKE_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
OUT_DIR       = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/multimodal_fusion"

SEQ_LEN  = 6
IMG_SIZE = 224
SEED     = 42
MAX_LEN  = 64600

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, SAFEEAR_DIR)
print(f"Device: {device}\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def compute_metrics(labels, probs):
    preds = (np.array(probs) > 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return acc, auc, eer, fpr, tpr

def get_clip_name(filename):
    name = Path(filename).stem
    name = name.replace("real_", "").replace("fake_", "")
    return name.split("__frame")[0]

# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — VISUAL INFERENCE (FakeFormer)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("VISUAL INFERENCE (FakeFormer)")
print("=" * 55)

# Load visual model
sys.path.insert(0, str(Path(VISUAL_CKPT).parent.parent.parent / "face"))
from train_fakeformer import FakeFormer, rgb_to_freq_map, SequenceDataset, clips_to_sequences

ckpt = torch.load(VISUAL_CKPT)
cfg  = ckpt["config"]

visual_model = FakeFormer(
    d_model=cfg["d_model"], nhead=cfg["nhead"], num_layers=cfg["num_layers"]
).to(device)
visual_model.load_state_dict(ckpt["model_state_dict"])
visual_model.eval()
print(f"FakeFormer loaded (epoch {ckpt['epoch']}, val AUC={ckpt['val_auc']:.4f})\n")

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Build test sequences using same seed/split as training
real_frames = sorted(Path(FACE_REAL_DIR).glob("*.jpg"))
fake_frames = sorted(Path(FACE_FAKE_DIR).glob("*.jpg"))

real_clips = defaultdict(list)
fake_clips = defaultdict(list)
for f in real_frames: real_clips[get_clip_name(f.name)].append(str(f))
for f in fake_frames: fake_clips[get_clip_name(f.name)].append(str(f))
for c in real_clips: real_clips[c].sort()
for c in fake_clips: fake_clips[c].sort()

TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
real_clip_names = sorted(real_clips.keys())
fake_clip_names = sorted(fake_clips.keys())
random.seed(SEED)
random.shuffle(real_clip_names)
random.shuffle(fake_clip_names)

def split_clips(names):
    n = len(names)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    return names[:n_train], names[n_train:n_train+n_val], names[n_train+n_val:]

_, _, real_test_clips = split_clips(real_clip_names)
_, _, fake_test_clips = split_clips(fake_clip_names)

test_seqs = (
    clips_to_sequences({c: real_clips[c] for c in real_test_clips if c in real_clips}, 0, SEQ_LEN) +
    clips_to_sequences({c: fake_clips[c] for c in fake_test_clips if c in fake_clips}, 1, SEQ_LEN)
)

from torch.utils.data import DataLoader
test_loader = DataLoader(SequenceDataset(test_seqs, val_tf),
                         batch_size=4, shuffle=False, num_workers=4)

visual_clip_scores  = defaultdict(list)
visual_clip_labels  = {}

with torch.no_grad():
    for spatial, freq, labels, clip_names in test_loader:
        spatial = spatial.to(device)
        freq    = freq.to(device)
        logits  = visual_model(spatial, freq)
        probs   = torch.sigmoid(logits).cpu().numpy()
        for prob, label, clip in zip(probs, labels.numpy(), clip_names):
            visual_clip_scores[clip].append(float(prob))
            visual_clip_labels[clip] = int(label)

visual_clips   = sorted(visual_clip_scores.keys())
visual_labels  = np.array([visual_clip_labels[c] for c in visual_clips])
visual_probs   = np.array([np.mean(visual_clip_scores[c]) for c in visual_clips])

v_acc, v_auc, v_eer, _, _ = compute_metrics(visual_labels, visual_probs)
print(f"Visual  | Acc: {v_acc*100:.2f}%  AUC: {v_auc:.4f}  EER: {v_eer*100:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — AUDIO SCORES (from FakeFormerAudio test run score.csv)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("AUDIO SCORES (FakeFormerAudio)")
print("=" * 55)

AUDIO_SCORE_CSV = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/SafeEar/Exps/FakeFormerAudioFinetuneV4/score.csv"

# score.csv format: filepath, real_prob, label(0=real,1=fake)
# score = real probability → convert to fake prob = 1 - real_prob
audio_clip_scores = {}
audio_clip_labels_csv = {}

with open(AUDIO_SCORE_CSV) as f:
    for line in f:
        parts = line.strip().split(",")
        if len(parts) < 3:
            continue
        fpath     = parts[0]
        real_prob = float(parts[1])
        label     = int(parts[2])
        base = Path(fpath).stem.replace("fake_", "").replace("real_", "")
        audio_clip_scores[base]      = 1.0 - real_prob  # convert to fake probability
        audio_clip_labels_csv[base]  = label

print(f"Loaded {len(audio_clip_scores)} audio clip scores from score.csv")

# Match clips present in both modalities
common_clips = sorted(set(visual_clips) & set(audio_clip_scores.keys()))
print(f"Clips matched between audio and visual: {len(common_clips)}")

matched_labels = np.array([visual_clip_labels[c] for c in common_clips])
matched_visual = np.array([np.mean(visual_clip_scores[c]) for c in common_clips])
matched_audio  = np.array([audio_clip_scores[c] for c in common_clips])

v_acc2, v_auc2, v_eer2, _, _ = compute_metrics(matched_labels, matched_visual)
a_acc,  a_auc,  a_eer,  _, _ = compute_metrics(matched_labels, matched_audio)
print(f"Visual  | Acc: {v_acc2*100:.2f}%  AUC: {v_auc2:.4f}  EER: {v_eer2*100:.2f}%")
print(f"Audio   | Acc: {a_acc*100:.2f}%  AUC: {a_auc:.4f}  EER: {a_eer*100:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — FUSION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("MULTIMODAL FUSION")
print("=" * 55)

# α sweep to find best weight
best_eer, best_alpha = 1.0, 0.5
alpha_range = np.arange(0.0, 1.05, 0.05)
eer_curve   = []

for alpha in alpha_range:
    fused = alpha * matched_visual + (1 - alpha) * matched_audio
    try:
        _, _, eer, _, _ = compute_metrics(matched_labels, fused)
        eer_curve.append(eer)
        if eer < best_eer:
            best_eer   = eer
            best_alpha = alpha
    except Exception:
        eer_curve.append(1.0)

# Final fusion with equal weights (α=0.5) and best α
fused_equal = 0.5 * matched_visual + 0.5 * matched_audio
fused_best  = best_alpha * matched_visual + (1 - best_alpha) * matched_audio

f_acc_eq, f_auc_eq, f_eer_eq, fpr_eq, tpr_eq = compute_metrics(matched_labels, fused_equal)
f_acc_b,  f_auc_b,  f_eer_b,  fpr_b,  tpr_b  = compute_metrics(matched_labels, fused_best)

print(f"\nResults on {len(common_clips)} matched clips:")
print(f"{'Model':<30} {'Acc':>8} {'AUC':>8} {'EER':>8}")
print("-" * 58)
print(f"{'Visual only (FakeFormer)':<30} {v_acc2*100:>7.2f}% {v_auc2:>8.4f} {v_eer2*100:>7.2f}%")
print(f"{'Audio only (FakeFormerAudio)':<30} {a_acc*100:>7.2f}% {a_auc:>8.4f} {a_eer*100:>7.2f}%")
print(f"{'Fusion α=0.5 (equal weight)':<30} {f_acc_eq*100:>7.2f}% {f_auc_eq:>8.4f} {f_eer_eq*100:>7.2f}%")
print(f"{'Fusion α={best_alpha:.2f} (best)':<30} {f_acc_b*100:>7.2f}% {f_auc_b:>8.4f} {f_eer_b*100:>7.2f}%")
print(f"\nBest alpha: {best_alpha:.2f}  (visual weight)")

# ── Visualize ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.patch.set_facecolor("#0f0f1a")
COLORS = ["#7b68ee", "#00d4aa", "#ff6b6b", "#ffd700"]

def style_ax(ax):
    ax.set_facecolor("#13131f")
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#2a2a3e")
    ax.grid(True, color="#2a2a3e", linewidth=0.6, linestyle="--")
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#e0e0ff")

for ax in axes: style_ax(ax)

# ROC curves
_, _, _, fpr_v, tpr_v = compute_metrics(matched_labels, matched_visual)
_, _, _, fpr_a, tpr_a = compute_metrics(matched_labels, matched_audio)
axes[0].plot(fpr_v*100, tpr_v*100, color=COLORS[0], lw=2, label=f"Visual AUC={v_auc2:.4f}")
axes[0].plot(fpr_a*100, tpr_a*100, color=COLORS[1], lw=2, label=f"Audio  AUC={a_auc:.4f}")
axes[0].plot(fpr_eq*100, tpr_eq*100, color=COLORS[2], lw=2.5, label=f"Fusion AUC={f_auc_eq:.4f}")
axes[0].plot([0,100],[0,100], color="#555", lw=1, linestyle="--")
axes[0].legend(fontsize=8, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[0].set_title("ROC Curves Comparison")
axes[0].set_xlabel("FPR (%)")
axes[0].set_ylabel("TPR (%)")

# Alpha sweep
axes[1].plot(alpha_range, [e*100 for e in eer_curve], color=COLORS[0], lw=2)
axes[1].axvline(best_alpha, color=COLORS[2], linestyle="--", lw=1.5, label=f"Best α={best_alpha:.2f}")
axes[1].scatter([best_alpha], [best_eer*100], color=COLORS[2], s=80, zorder=5)
axes[1].legend(fontsize=9, facecolor="#1e1e2e", labelcolor="#e0e0ff")
axes[1].set_title("EER vs Fusion Weight α")
axes[1].set_xlabel("α (visual weight)")
axes[1].set_ylabel("EER (%)")

# Bar chart comparison
models  = ["Visual\nonly", "Audio\nonly", "Fusion\nα=0.5", f"Fusion\nα={best_alpha:.2f}"]
eers    = [v_eer2*100, a_eer*100, f_eer_eq*100, f_eer_b*100]
bcolors = [COLORS[0], COLORS[1], COLORS[3], COLORS[2]]
bars = axes[2].bar(models, eers, color=bcolors, alpha=0.85)
for bar, eer in zip(bars, eers):
    axes[2].text(bar.get_x() + bar.get_width()/2, eer + 0.1,
                 f"{eer:.2f}%", ha="center", va="bottom", fontsize=9, color="#e0e0ff")
axes[2].set_title("EER Comparison")
axes[2].set_ylabel("EER (%)")

fig.suptitle("FakeFormer Multimodal Fusion — Audio + Visual Deepfake Detection",
             color="#e0e0ff", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fusion_results.png"), dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nResults saved → {OUT_DIR}/fusion_results.png")
