"""
Generate fake (TTS) audio from real transcripts using XTTS.
Reads transcripts from: transcripts/
Reads real audio from:  audio/  (used as voice reference for cloning)
Saves fake audio to:    fake/audio/

Install: pip install TTS
"""

import os
import json
from pathlib import Path
from TTS.api import TTS

TRANSCRIPT_DIR = "./transcripts"
REAL_AUDIO_DIR = "./audio"
FAKE_AUDIO_DIR = "./fake/audio"

os.makedirs(FAKE_AUDIO_DIR, exist_ok=True)

# XTTS v2 — voice cloning TTS (sounds very realistic / fake)
print("Loading XTTS model (first run will download ~2GB)...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)

transcript_files = sorted(Path(TRANSCRIPT_DIR).glob("*.json"))
print(f"Found {len(transcript_files)} transcripts\n")

success, failed = 0, 0

for i, transcript_path in enumerate(transcript_files):
    clip_id = transcript_path.stem
    fake_audio_path = os.path.join(FAKE_AUDIO_DIR, f"{clip_id}.wav")
    real_audio_path = os.path.join(REAL_AUDIO_DIR, f"{clip_id}.wav")

    if os.path.exists(fake_audio_path):
        print(f"[{i+1}/{len(transcript_files)}] {clip_id} — already exists, skipping.")
        success += 1
        continue

    # Load transcript text
    with open(transcript_path) as f:
        transcript = json.load(f)

    text = transcript.get("text", "").strip()
    if not text:
        print(f"[{i+1}/{len(transcript_files)}] {clip_id} — empty transcript, skipping.")
        continue

    if not os.path.exists(real_audio_path):
        print(f"[{i+1}/{len(transcript_files)}] {clip_id} — real audio not found, skipping.")
        failed += 1
        continue

    print(f"[{i+1}/{len(transcript_files)}] {clip_id}")
    print(f"  Text: {text[:80]}...")

    try:
        # Voice cloning: uses real audio as speaker reference
        # This makes the fake sound like the same person → harder to detect
        tts.tts_to_file(
            text=text,
            speaker_wav=real_audio_path,
            language="en",
            file_path=fake_audio_path
        )
        print(f"  Fake audio saved: {fake_audio_path}")
        success += 1

    except Exception as e:
        print(f"  ERROR: {e}")
        failed += 1

print(f"\nDone! Success: {success}, Failed: {failed}")
print(f"Fake audio saved to: {FAKE_AUDIO_DIR}/")
