"""
Build the final manifest.csv combining real and fake samples.
Each row = one sample with label 0 (real) or 1 (fake).

Output: manifest.csv
"""

import os
import json
import csv
from pathlib import Path

REAL_AUDIO_DIR  = "./audio"
FAKE_AUDIO_DIR  = "./fake/audio"
REAL_FRAMES_DIR = "./frames"
TRANSCRIPT_DIR  = "./transcripts"
MANIFEST_PATH   = "./manifest.csv"
METADATA_PATH   = "./english_metadata.json"

# Load TalkVid metadata for speaker info
metadata = {}
if os.path.exists(METADATA_PATH):
    with open(METADATA_PATH) as f:
        records = json.load(f)
    for r in records:
        metadata[r["id"]] = r.get("info", {})

rows = []

# --- REAL samples (label = 0) ---
for audio_path in sorted(Path(REAL_AUDIO_DIR).glob("*.wav")):
    clip_id = audio_path.stem
    frames_path = os.path.join(REAL_FRAMES_DIR, clip_id)
    transcript_path = os.path.join(TRANSCRIPT_DIR, f"{clip_id}.json")

    transcript_text = ""
    if os.path.exists(transcript_path):
        with open(transcript_path) as f:
            transcript_text = json.load(f).get("text", "")

    num_frames = 0
    if os.path.exists(frames_path):
        num_frames = len(list(Path(frames_path).glob("*.jpg")))

    info = metadata.get(clip_id, {})

    rows.append({
        "clip_id":      clip_id,
        "label":        0,
        "split":        "real",
        "audio_path":   str(audio_path),
        "frames_path":  frames_path,
        "num_frames":   num_frames,
        "transcript":   transcript_text,
        "gender":       info.get("Gender", ""),
        "age_group":    info.get("Age Group", ""),
        "ethnicity":    info.get("Ethnicity", ""),
        "language":     info.get("Language", "English"),
    })

# --- FAKE samples (label = 1) ---
for audio_path in sorted(Path(FAKE_AUDIO_DIR).glob("*.wav")):
    clip_id = audio_path.stem
    transcript_path = os.path.join(TRANSCRIPT_DIR, f"{clip_id}.json")

    transcript_text = ""
    if os.path.exists(transcript_path):
        with open(transcript_path) as f:
            transcript_text = json.load(f).get("text", "")

    info = metadata.get(clip_id, {})

    rows.append({
        "clip_id":      f"{clip_id}_fake",
        "label":        1,
        "split":        "fake",
        "audio_path":   str(audio_path),
        "frames_path":  "",        # no fake frames yet
        "num_frames":   0,
        "transcript":   transcript_text,
        "gender":       info.get("Gender", ""),
        "age_group":    info.get("Age Group", ""),
        "ethnicity":    info.get("Ethnicity", ""),
        "language":     info.get("Language", "English"),
    })

# Write CSV
fieldnames = ["clip_id", "label", "split", "audio_path", "frames_path",
              "num_frames", "transcript", "gender", "age_group", "ethnicity", "language"]

with open(MANIFEST_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

real_count = sum(1 for r in rows if r["label"] == 0)
fake_count = sum(1 for r in rows if r["label"] == 1)

print(f"Manifest saved to: {MANIFEST_PATH}")
print(f"  Real samples (label=0): {real_count}")
print(f"  Fake samples (label=1): {fake_count}")
print(f"  Total: {len(rows)}")
