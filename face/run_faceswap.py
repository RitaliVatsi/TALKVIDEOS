"""
Batch face swap using InsightFace inswapper_128.
For each real frame, swaps face with a random different person from the dataset.

Real frames:  dataset/frames/       → label 0
Fake frames:  dataset/frames_anon/  → label 1

Usage:
    python run_faceswap.py
"""

import os
import random
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from pathlib import Path

FRAMES_DIR  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
OUT_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
MODEL_PATH  = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/face/models/inswapper_128.onnx"

os.makedirs(OUT_DIR, exist_ok=True)
random.seed(42)

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading face analyser...")
app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

print("Loading inswapper...")
swapper = insightface.model_zoo.get_model(MODEL_PATH, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("Models loaded.\n")

# ── Collect all frames ────────────────────────────────────────────────────────
all_frames = sorted(Path(FRAMES_DIR).glob("*.jpg"))
print(f"Found {len(all_frames)} frames\n")

success, failed, skipped, no_face = 0, 0, 0, 0

for i, frame_path in enumerate(all_frames):
    out_path = os.path.join(OUT_DIR, frame_path.name)

    if os.path.exists(out_path):
        skipped += 1
        continue

    try:
        # Load source image
        src_img = cv2.imread(str(frame_path))
        src_faces = app.get(src_img)

        if len(src_faces) == 0:
            # No face — copy original
            cv2.imwrite(out_path, src_img)
            no_face += 1
            print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → no face, copied original")
            continue

        # Pick random different frame from a different video as donor
        video_name = "_".join(frame_path.stem.split("_")[:3])  # e.g. talkvid_en_English
        other_frames = [f for f in all_frames if not f.name.startswith(video_name)]
        if not other_frames:
            other_frames = [f for f in all_frames if f.name != frame_path.name]

        # Try up to 10 random donors to find one with a detectable face
        donor_face = None
        for _ in range(10):
            donor_path = random.choice(other_frames)
            donor_img = cv2.imread(str(donor_path))
            donor_faces = app.get(donor_img)
            if len(donor_faces) > 0:
                donor_face = donor_faces[0]
                break

        if donor_face is None:
            cv2.imwrite(out_path, src_img)
            no_face += 1
            print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → no donor face found, copied original")
            continue

        # Swap face — replace source face with donor identity
        result = src_img.copy()
        for src_face in src_faces:
            result = swapper.get(result, src_face, donor_face, paste_back=True)

        cv2.imwrite(out_path, result)
        success += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → swapped with {donor_path.name}")

    except Exception as e:
        failed += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → ERROR: {e}")

    if (i + 1) % 100 == 0:
        print(f"\n  Progress: {success} swapped | {no_face} no-face | {skipped} skipped | {failed} failed\n")

print(f"\nDone!")
print(f"  Swapped : {success}")
print(f"  No face : {no_face} (copied original)")
print(f"  Skipped : {skipped}")
print(f"  Failed  : {failed}")
print(f"\nFake frames saved to: {OUT_DIR}/")
