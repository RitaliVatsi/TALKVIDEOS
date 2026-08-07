"""
GradCAM Visualization for FakeFormer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Shows WHERE in the face FakeFormer detects fakeness.
Generates heatmap overlays on real vs fake face crops.

Output: results/gradcam/
  - gradcam_grid.png        : grid of real vs fake with heatmaps
  - gradcam_real_XX.png     : individual real face heatmaps
  - gradcam_fake_XX.png     : individual fake face heatmaps

Usage:
    conda activate safeear_official
    python gradcam_fakeformer.py
"""

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/face")
from train_fakeformer import FakeFormer, rgb_to_freq_map

# ── Config ────────────────────────────────────────────────────────────────────
CKPT_PATH  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/fakeformer/best_model.pth"
REAL_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FAKE_DIR   = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
OUT_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/results/gradcam"
NUM_PAIRS  = 6   # number of real/fake pairs to visualize
IMG_SIZE   = 224
SEQ_LEN    = 6
SEED       = 99

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load FakeFormer ───────────────────────────────────────────────────────────
ckpt = torch.load(CKPT_PATH, map_location=device)
cfg  = ckpt["config"]
model = FakeFormer(d_model=cfg["d_model"], nhead=cfg["nhead"],
                   num_layers=cfg["num_layers"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"FakeFormer loaded (epoch {ckpt['epoch']})\n")

# ── Transform ─────────────────────────────────────────────────────────────────
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── GradCAM implementation ────────────────────────────────────────────────────
class GradCAM:
    """
    Computes GradCAM heatmap for the spatial CNN stream (EfficientNet-B4).
    Hooks into the last convolutional block to get gradients and activations.
    """
    def __init__(self, model):
        self.model  = model
        self.grads  = None
        self.acts   = None
        self._register_hooks()

    def _register_hooks(self):
        # Target: last block of EfficientNet-B4 features
        target_layer = self.model.spatial_cnn[0][-1]  # last block in features

        def forward_hook(module, input, output):
            self.acts = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.grads = grad_out[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def compute(self, spatial_seq, freq_seq):
        """
        spatial_seq: (1, T, 3, H, W)
        freq_seq   : (1, T, 1, H, W)
        Returns heatmap (H, W) for the middle frame of the sequence
        """
        self.model.zero_grad()
        spatial_seq = spatial_seq.requires_grad_(True)

        logit = self.model(spatial_seq, freq_seq)
        score = torch.sigmoid(logit)

        # Backprop fake score
        score.backward()

        # GradCAM: global average pool gradients over spatial dims
        grads = self.grads  # (B*T, C, h, w)
        acts  = self.acts   # (B*T, C, h, w)

        # Use middle frame
        T = spatial_seq.shape[1]
        mid = T // 2
        g = grads[mid]   # (C, h, w)
        a = acts[mid]    # (C, h, w)

        weights = g.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * a).sum(dim=0)              # (h, w)
        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = cam.cpu().numpy()

        # Resize to input size
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        return cam, score.item()


gradcam = GradCAM(model)

# ── Helper: overlay heatmap on image ─────────────────────────────────────────
def overlay_heatmap(img_pil, cam, alpha=0.45):
    """Overlay GradCAM heatmap on PIL image. Returns PIL image."""
    img_np = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap + (1 - alpha) * img_np).astype(np.uint8)
    return Image.fromarray(overlay)

# ── Helper: build sequence from a single frame ────────────────────────────────
def frame_to_seq(img_pil):
    """Repeat single frame to fill sequence length."""
    t = tf(img_pil)
    spatial = t.unsqueeze(0).repeat(SEQ_LEN, 1, 1, 1).unsqueeze(0).to(device)
    freq    = rgb_to_freq_map(t).unsqueeze(0).repeat(SEQ_LEN, 1, 1, 1).unsqueeze(0).to(device)
    return spatial, freq

# ── Pick matched real/fake pairs ──────────────────────────────────────────────
real_files = sorted(Path(REAL_DIR).glob("*.jpg"))
fake_map   = {f.name: f for f in Path(FAKE_DIR).glob("*.jpg")}
matched    = [(r, fake_map[r.name]) for r in real_files if r.name in fake_map]
random.shuffle(matched)
pairs = matched[:NUM_PAIRS]
print(f"Selected {len(pairs)} real/fake pairs for visualization\n")

# ── Generate GradCAM for each pair ───────────────────────────────────────────
fig, axes = plt.subplots(NUM_PAIRS, 4, figsize=(16, NUM_PAIRS * 3.5))
fig.patch.set_facecolor("#0f0f1a")

col_titles = ["Real Face", "GradCAM (Real)", "Fake Face", "GradCAM (Fake)"]
for col, title in enumerate(col_titles):
    axes[0, col].set_title(title, color="#e0e0ff", fontsize=11, fontweight="bold", pad=8)

for row, (real_path, fake_path) in enumerate(pairs):
    real_img = Image.open(real_path).convert("RGB")
    fake_img = Image.open(fake_path).convert("RGB")

    # GradCAM for real
    s_real, f_real = frame_to_seq(real_img)
    cam_real, score_real = gradcam.compute(s_real, f_real)
    overlay_real = overlay_heatmap(real_img, cam_real)

    # GradCAM for fake
    s_fake, f_fake = frame_to_seq(fake_img)
    cam_fake, score_fake = gradcam.compute(s_fake, f_fake)
    overlay_fake = overlay_heatmap(fake_img, cam_fake)

    pred_real = "FAKE" if score_real > 0.5 else "REAL"
    pred_fake = "FAKE" if score_fake > 0.5 else "REAL"
    ok_real   = "✓" if pred_real == "REAL" else "✗"
    ok_fake   = "✓" if pred_fake == "FAKE" else "✗"

    imgs = [real_img, overlay_real, fake_img, overlay_fake]
    labels = [
        f"{ok_real} GT:REAL  Pred:{pred_real}\nScore:{score_real:.3f}",
        f"Attention map\n(brighter = more suspicious)",
        f"{ok_fake} GT:FAKE  Pred:{pred_fake}\nScore:{score_fake:.3f}",
        f"Attention map\n(brighter = more suspicious)",
    ]
    colors = [
        "#00d4aa" if pred_real == "REAL" else "#ff6b6b",
        "#7b68ee",
        "#00d4aa" if pred_fake == "FAKE" else "#ff6b6b",
        "#7b68ee",
    ]

    for col, (img, lbl, color) in enumerate(zip(imgs, labels, colors)):
        ax = axes[row, col]
        ax.imshow(img)
        ax.axis("off")
        ax.set_facecolor("#0f0f1a")
        ax.set_xlabel(lbl, color=color, fontsize=8, labelpad=4)
        ax.xaxis.set_label_position("bottom")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2)

    print(f"Pair {row+1}: {real_path.name}")
    print(f"  Real → score={score_real:.3f} pred={pred_real}")
    print(f"  Fake → score={score_fake:.3f} pred={pred_fake}")

fig.suptitle("FakeFormer GradCAM — Where does the model detect fakeness?",
             color="#e0e0ff", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout(h_pad=2.5)

out_path = os.path.join(OUT_DIR, "gradcam_grid.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nSaved → {out_path}")
