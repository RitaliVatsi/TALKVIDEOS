"""
For each real frame:
  - Generate 4 face swaps with 4 different random donor faces
  - Score each swap using face similarity (how natural it looks)
  - Save the BEST fake to dataset/frames_anon/
  - Save a comparison grid to dataset/comparisons/ for visual inspection

Usage:
    export LD_LIBRARY_PATH=/home/krishna/miniconda3/envs/face_anon/lib/python3.9/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    python run_best_faceswap.py
"""

import os
import random
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from pathlib import Path
from PIL import Image

FRAMES_DIR  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
COMP_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/comparisons"
MODEL_PATH  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/face/models/inswapper_128.onnx"
NUM_CANDIDATES = 4   # number of different fakes to generate per frame

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(COMP_DIR, exist_ok=True)
random.seed(42)

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading models...")
app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
swapper = insightface.model_zoo.get_model(MODEL_PATH, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("Models loaded.\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_face_sharpness(img):
    """Higher = sharper = better quality swap"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_face_naturalness(img, face):
    """Score based on face detection confidence + sharpness"""
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1, y1 = max(0, x1), max(0, y1)
    face_crop = img[y1:y2, x1:x2]
    if face_crop.size == 0:
        return 0
    sharpness = get_face_sharpness(face_crop)
    confidence = face.det_score
    return float(sharpness * confidence)

def make_comparison_grid(real_img, candidates, best_idx, save_path):
    """Save a grid: real | fake1 | fake2 | fake3 | fake4 (best highlighted)"""
    h, w = 300, 400
    real_resized = cv2.resize(real_img, (w, h))

    cols = [real_resized]
    for idx, (cand_img, score) in enumerate(candidates):
        c = cv2.resize(cand_img, (w, h))
        # Green border on best
        border_color = (0, 255, 0) if idx == best_idx else (80, 80, 80)
        c = cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=border_color)
        c = cv2.resize(c, (w, h))
        # Label
        label = f"Fake {idx+1}  score:{score:.0f}"
        if idx == best_idx:
            label += "  BEST"
        cv2.putText(c, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if idx == best_idx else (180, 180, 180), 1)
        cols.append(c)

    cv2.putText(real_resized, "REAL", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cols[0] = real_resized

    grid = np.hstack(cols)
    cv2.imwrite(save_path, grid)

# ── Collect frames ────────────────────────────────────────────────────────────
all_frames = sorted(Path(FRAMES_DIR).glob("*.jpg"))
print(f"Found {len(all_frames)} frames\n")

success, failed, skipped, no_face = 0, 0, 0, 0

for i, frame_path in enumerate(all_frames):
    out_path  = os.path.join(OUT_DIR, frame_path.name)
    comp_path = os.path.join(COMP_DIR, frame_path.stem + "_comparison.jpg")

    if os.path.exists(out_path):
        skipped += 1
        continue

    try:
        src_img   = cv2.imread(str(frame_path))
        src_faces = app.get(src_img)

        if len(src_faces) == 0:
            cv2.imwrite(out_path, src_img)
            no_face += 1
            print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → no face")
            continue

        src_face = src_faces[0]

        # Get donor pool — frames from different videos
        video_name = "_".join(frame_path.stem.split("_")[:3])
        donor_pool = [f for f in all_frames if not f.name.startswith(video_name)]
        if len(donor_pool) < NUM_CANDIDATES:
            donor_pool = [f for f in all_frames if f.name != frame_path.name]

        # Generate NUM_CANDIDATES different fakes
        candidates = []
        used_donors = set()

        while len(candidates) < NUM_CANDIDATES:
            donor_path = random.choice(donor_pool)
            if donor_path.name in used_donors:
                continue
            used_donors.add(donor_path.name)

            donor_img   = cv2.imread(str(donor_path))
            donor_faces = app.get(donor_img)
            if len(donor_faces) == 0:
                continue

            result = src_img.copy()
            result = swapper.get(result, src_face, donor_faces[0], paste_back=True)

            # Score this fake
            result_faces = app.get(result)
            if result_faces:
                score = get_face_naturalness(result, result_faces[0])
            else:
                score = get_face_sharpness(result)

            candidates.append((result, score, donor_path.name))

        if not candidates:
            cv2.imwrite(out_path, src_img)
            no_face += 1
            continue

        # Pick best scoring fake
        best_idx  = max(range(len(candidates)), key=lambda x: candidates[x][1])
        best_fake = candidates[best_idx][0]

        # Save best fake
        cv2.imwrite(out_path, best_fake)

        # Save comparison grid (first 10 frames or every 50th)
        if success < 10 or (i + 1) % 50 == 0:
            make_comparison_grid(
                src_img,
                [(c[0], c[1]) for c in candidates],
                best_idx,
                comp_path
            )

        success += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → best: fake {best_idx+1} "
              f"(score={candidates[best_idx][1]:.0f}) | donor: {candidates[best_idx][2]}")

    except Exception as e:
        failed += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → ERROR: {e}")

    if (i + 1) % 100 == 0:
        print(f"\n  Progress: {success} done | {skipped} skipped | {no_face} no-face | {failed} failed\n")

print(f"\nDone!")
print(f"  Best fakes saved : {success}  → {OUT_DIR}/")
print(f"  Comparisons      : {COMP_DIR}/")
print(f"  No face          : {no_face}")
print(f"  Failed           : {failed}")
