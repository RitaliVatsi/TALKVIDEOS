"""
Transcribe real audio using OpenAI Whisper.
Reads from: audio/
Saves to:   transcripts/<clip_id>.json  (text + word-level timestamps)

Install: pip install openai-whisper
"""

import os
import json
import whisper
from pathlib import Path

AUDIO_DIR = "./audio"
TRANSCRIPT_DIR = "./transcripts"
MODEL_SIZE = "base"  # options: tiny, base, small, medium, large

os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

print(f"Loading Whisper model: {MODEL_SIZE} ...")
model = whisper.load_model(MODEL_SIZE)

audio_files = sorted(Path(AUDIO_DIR).glob("*.wav"))
print(f"Found {len(audio_files)} audio files\n")

success, failed = 0, 0

for i, audio_path in enumerate(audio_files):
    clip_id = audio_path.stem
    out_path = os.path.join(TRANSCRIPT_DIR, f"{clip_id}.json")

    if os.path.exists(out_path):
        print(f"[{i+1}/{len(audio_files)}] {clip_id} — already transcribed, skipping.")
        success += 1
        continue

    print(f"[{i+1}/{len(audio_files)}] Transcribing {clip_id} ...")
    try:
        result = model.transcribe(
            str(audio_path),
            language="en",
            word_timestamps=True,
            verbose=False
        )

        transcript = {
            "clip_id": clip_id,
            "text": result["text"].strip(),
            "segments": [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                    "words": [
                        {"word": w["word"].strip(), "start": w["start"], "end": w["end"]}
                        for w in seg.get("words", [])
                    ]
                }
                for seg in result["segments"]
            ]
        }

        with open(out_path, "w") as f:
            json.dump(transcript, f, indent=2)

        print(f"  Text: {transcript['text'][:80]}...")
        success += 1

    except Exception as e:
        print(f"  ERROR: {e}")
        failed += 1

print(f"\nDone! Success: {success}, Failed: {failed}")
print(f"Transcripts saved to: {TRANSCRIPT_DIR}/")
