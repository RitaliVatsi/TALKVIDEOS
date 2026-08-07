"""
Extract face crops from real and fake frames.
Saves cropped faces to:
  dataset/frames_face/       ← real face crops
  dataset/frames_anon_face/  ← fake face crops

Usage:
    export LD_LIBRARY_PATH=/home/krishna/miniconda3/envs/face_anon/lib/python3.9/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
    python extract_face_crops.py
"""

import os
import cv2
import numpy as np
from pathlib import Path
from insightface.app import FaceAnalysis

REAL_DIR      = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
FAKE_DIR      = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
REAL_CROP_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_face"
FAKE_CROP_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon_face"
CROP_SIZE     = 224

os.makedirs(REAL_CROP_DIR, exist_ok=True)
os.makedirs(FAKE_CROP_DIR, exist_ok=True)

print("Loading face detector...")
app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
print("Ready.\n")

def extract_and_save(src_dir, out_dir, label):
    frames = sorted(Path(src_dir).glob("*.jpg"))
    success, no_face, skipped = 0, 0, 0

    for i, frame_path in enumerate(frames):
        out_path = os.path.join(out_dir, frame_path.name)
        if os.path.exists(out_path):
            skipped += 1
            continue

        img = cv2.imread(str(frame_path))
        if img is None:
            no_face += 1
            continue

        faces = app.get(img)
        if not faces:
            no_face += 1
            continue

        # Pick largest face
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        x1, y1, x2, y2 = [int(v) for v in face.bbox]

        # Add 20% padding around face
        pad_x = int((x2 - x1) * 0.20)
        pad_y = int((y2 - y1) * 0.20)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(img.shape[1], x2 + pad_x)
        y2 = min(img.shape[0], y2 + pad_y)

        crop = img[y1:y2, x1:x2]
        crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
        cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        success += 1

        if (i + 1) % 100 == 0:
            print(f"  [{label}] {i+1}/{len(frames)} | saved={success} no_face={no_face}")

    print(f"  [{label}] Done: {success} saved | {no_face} no face | {skipped} skipped\n")
    return success

print("Extracting real face crops...")
extract_and_save(REAL_DIR, REAL_CROP_DIR, "REAL")

print("Extracting fake face crops...")
extract_and_save(FAKE_DIR, FAKE_CROP_DIR, "FAKE")

print("Done!")
print(f"  Real crops → {REAL_CROP_DIR}")
print(f"  Fake crops → {FAKE_CROP_DIR}")
