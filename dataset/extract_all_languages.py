"""
Extract audio + frames from all downloaded videos, language wise.
Reads from:  new_dataset/video_dataset/<lang>/videos/
Saves to:    new_dataset/video_dataset/<lang>/audio/
             new_dataset/video_dataset/<lang>/frames/

Run after download_all_languages.py
"""

import os
import csv
import subprocess
from pathlib import Path

BASE_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/new_dataset/video_dataset"
TRACKER_PATH = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/new_dataset/master_tracker.csv"
FPS          = 25

LANGUAGES = [
    "english", "chinese", "arabic", "polish", "german",
    "russian", "french", "korean", "portuguese", "japanese",
    "thai", "spanish", "italian", "hindi", "other"
]

# Load tracker
tracker = {}
if os.path.exists(TRACKER_PATH):
    with open(TRACKER_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            tracker[row["clip_id"]] = row

total_success, total_failed = 0, 0

for lang in LANGUAGES:
    lang_dir    = os.path.join(BASE_DIR, lang)
    video_dir   = lang_dir
    audio_dir   = os.path.join(lang_dir, "audio")
    frames_dir  = os.path.join(lang_dir, "frames")

    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    videos = sorted(Path(video_dir).glob("*.mp4"))
    if not videos:
        continue

    print(f"\n{'='*50}")
    print(f"  {lang.upper()} — {len(videos)} videos")
    print(f"{'='*50}")

    for i, video_path in enumerate(videos):
        clip_id      = video_path.stem
        audio_path   = os.path.join(audio_dir, f"{clip_id}.wav")
        frame_outdir = os.path.join(frames_dir, clip_id)

        print(f"  [{i+1}/{len(videos)}] {clip_id}")

        # ── Extract Audio ──────────────────────────────────────────────────
        if os.path.exists(audio_path):
            print(f"    Audio: already exists")
        else:
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-ar", "16000", "-ac", "1",
                "-c:a", "pcm_s16le", audio_path,
                "-hide_banner", "-loglevel", "error"
            ]
            result = subprocess.run(cmd)
            if result.returncode == 0:
                print(f"    Audio: saved")
                # Update tracker
                if clip_id in tracker:
                    tracker[clip_id]["audio_path"]      = audio_path
                    tracker[clip_id]["audio_extracted"] = "yes"
            else:
                print(f"    Audio: FAILED")
                total_failed += 1
                continue

        # ── Extract Frames ─────────────────────────────────────────────────
        os.makedirs(frame_outdir, exist_ok=True)
        if len(list(Path(frame_outdir).glob("*.jpg"))) > 0:
            print(f"    Frames: already exist")
        else:
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vf", f"fps={FPS}",
                "-q:v", "2",
                os.path.join(frame_outdir, "%04d.jpg"),
                "-hide_banner", "-loglevel", "error"
            ]
            result = subprocess.run(cmd)
            if result.returncode == 0:
                count = len(list(Path(frame_outdir).glob("*.jpg")))
                print(f"    Frames: {count} images @ {FPS}fps")
                if clip_id in tracker:
                    tracker[clip_id]["frames_path"]      = frame_outdir
                    tracker[clip_id]["frames_extracted"] = "yes"
            else:
                print(f"    Frames: FAILED")
                total_failed += 1
                continue

        total_success += 1

    # Save tracker after each language
    if tracker:
        fields = list(next(iter(tracker.values())).keys())
        with open(TRACKER_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tracker.values())
        print(f"\n  Tracker updated.")

print(f"\n{'='*50}")
print(f"EXTRACTION DONE!")
print(f"  Success: {total_success}")
print(f"  Failed:  {total_failed}")
print(f"\nFolder summary:")
for lang in LANGUAGES:
    lang_dir = os.path.join(BASE_DIR, lang)
    videos   = len(list(Path(lang_dir).glob("*.mp4")))
    audios   = len(list(Path(os.path.join(lang_dir, "audio")).glob("*.wav"))) if os.path.exists(os.path.join(lang_dir, "audio")) else 0
    frames   = len(list(Path(os.path.join(lang_dir, "frames")).iterdir())) if os.path.exists(os.path.join(lang_dir, "frames")) else 0
    if videos > 0:
        print(f"  {lang:15s}: {videos} videos | {audios} audio | {frames} frame folders")
