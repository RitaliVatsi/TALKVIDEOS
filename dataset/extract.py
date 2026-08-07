"""
Extract frames and audio from all downloaded English video clips.

Output structure:
    dataset/
    ├── frames/<clip_id>/0001.jpg, 0002.jpg, ...
    └── audio/<clip_id>.wav
"""

import os
import subprocess
from pathlib import Path

VIDEO_DIR = "./videos"
FRAMES_DIR = "./frames"
AUDIO_DIR = "./audio"
FPS = 25  # frames per second to extract

os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

videos = sorted(Path(VIDEO_DIR).glob("*.mp4"))
print(f"Found {len(videos)} videos\n")

success, failed = 0, 0

for i, video_path in enumerate(videos):
    clip_id = video_path.stem
    frame_out_dir = os.path.join(FRAMES_DIR, clip_id)
    audio_out_path = os.path.join(AUDIO_DIR, f"{clip_id}.wav")

    print(f"[{i+1}/{len(videos)}] {clip_id}")

    # --- Extract Frames ---
    if os.path.exists(frame_out_dir) and len(os.listdir(frame_out_dir)) > 0:
        print(f"  Frames already exist, skipping.")
    else:
        os.makedirs(frame_out_dir, exist_ok=True)
        frame_cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps={FPS}",
            "-q:v", "2",           # high quality jpg
            os.path.join(frame_out_dir, "%04d.jpg"),
            "-hide_banner", "-loglevel", "error"
        ]
        result = subprocess.run(frame_cmd)
        if result.returncode == 0:
            count = len(os.listdir(frame_out_dir))
            print(f"  Frames: {count} images extracted at {FPS}fps")
        else:
            print(f"  ERROR extracting frames")
            failed += 1
            continue

    # --- Extract Audio ---
    if os.path.exists(audio_out_path):
        print(f"  Audio already exists, skipping.")
    else:
        audio_cmd = [
            "ffmpeg", "-i", str(video_path),
            "-vn",                 # no video
            "-ar", "16000",        # 16kHz sample rate (standard for speech)
            "-ac", "1",            # mono
            "-c:a", "pcm_s16le",   # 16-bit WAV
            audio_out_path,
            "-hide_banner", "-loglevel", "error"
        ]
        result = subprocess.run(audio_cmd)
        if result.returncode == 0:
            print(f"  Audio: saved to {audio_out_path}")
        else:
            print(f"  ERROR extracting audio")
            failed += 1
            continue

    success += 1

print(f"\nDone! Success: {success}, Failed: {failed}")
print(f"Frames → {FRAMES_DIR}/")
print(f"Audio  → {AUDIO_DIR}/")
