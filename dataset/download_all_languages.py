"""
Download ALL language videos from TalkVid dataset.
Saves everything organized by language with full record tracking.

Output structure:
    /talkvideos/data/<language>/
        videos/       ← downloaded .mp4 files
        audio/        ← extracted .wav files
        frames/       ← extracted jpg frames
        fake_audio/   ← TTS generated fake audio (later)
        transcripts/  ← Whisper transcripts (later)
        features/     ← HuBERT features (later)
        metadata.json ← all clip metadata for this language

    /talkvideos/data/
        master_tracker.csv  ← single file tracking ALL clips across all languages
"""

import os
import json
import subprocess
import csv
from datasets import load_dataset
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/data"
TRACKER_PATH = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/data/master_tracker.csv"

LANGUAGES = [
    "english", "chinese", "arabic", "polish", "german",
    "russian", "french", "korean", "portuguese", "japanese",
    "thai", "spanish", "italian", "hindi", "other"
]

# ── Load dataset ───────────────────────────────────────────────────────────────
print("Loading TalkVid dataset from HuggingFace...")
dataset = load_dataset("FreedomIntelligence/TalkVid", split="test")
print(f"Total samples: {len(dataset)}\n")

# Group by language
by_language = defaultdict(list)
for row in dataset:
    lang = row["info"]["Language"].lower().strip()
    by_language[lang].append(dict(row))

print("Language distribution:")
for lang in LANGUAGES:
    count = len(by_language.get(lang, []))
    print(f"  {lang:15s}: {count} clips")

# ── Download function ──────────────────────────────────────────────────────────
def download_clip(video_url, start_time, end_time, out_path):
    if os.path.exists(out_path):
        return "exists"
    cmd = [
        "/usr/local/bin/yt-dlp",
        "--download-sections", f"*{start_time}-{end_time}",
        "--force-keyframes-at-cuts",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
        "-o", out_path,
        video_url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return f"failed: {result.stderr.strip()[:80]}"
    return "success"

# ── Master tracker setup ───────────────────────────────────────────────────────
tracker_fields = [
    "clip_id", "language", "gender", "age_group", "ethnicity",
    "video_url", "start_time", "end_time", "duration",
    "video_path", "audio_path", "frames_path",
    "download_status", "audio_extracted", "frames_extracted",
    "transcript_done", "fake_audio_done", "features_done",
    "downloaded_at"
]

# Load existing tracker if exists
existing_records = {}
if os.path.exists(TRACKER_PATH):
    with open(TRACKER_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing_records[row["clip_id"]] = row
    print(f"\nLoaded {len(existing_records)} existing records from tracker")

# ── Download all languages ─────────────────────────────────────────────────────
all_records = {}
total_success, total_failed, total_exists = 0, 0, 0

for lang in LANGUAGES:
    records = by_language.get(lang, [])
    if not records:
        continue

    lang_dir    = os.path.join(BASE_DIR, lang)
    video_dir   = lang_dir   # videos go directly in the language folder
    os.makedirs(video_dir, exist_ok=True)

    # Save language metadata
    meta_path = os.path.join(lang_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  {lang.upper()} — {len(records)} clips")
    print(f"{'='*55}")

    success, failed, exists = 0, 0, 0

    for i, row in enumerate(records):
        info      = row["info"]
        clip_id   = row.get("id", f"{lang}_clip_{i}")
        video_url = info.get("Video Link", "")
        start     = row.get("start-time", 0)
        end       = row.get("end-time", 0)
        duration  = row.get("durations", "")
        out_path  = os.path.join(video_dir, f"{clip_id}.mp4")

        print(f"  [{i+1:3d}/{len(records)}] {clip_id[:50]}")

        # Skip if already in tracker and succeeded
        if clip_id in existing_records and existing_records[clip_id]["download_status"] in ["success", "exists"]:
            print(f"           Already downloaded, skipping.")
            all_records[clip_id] = existing_records[clip_id]
            exists += 1
            total_exists += 1
            continue

        status = download_clip(video_url, start, end, out_path)
        print(f"           Status: {status}")

        if status == "success":
            success += 1
            total_success += 1
        elif status == "exists":
            exists += 1
            total_exists += 1
        else:
            failed += 1
            total_failed += 1

        # Build tracker record
        all_records[clip_id] = {
            "clip_id":          clip_id,
            "language":         lang,
            "gender":           info.get("Gender", ""),
            "age_group":        info.get("Age Group", ""),
            "ethnicity":        info.get("Ethnicity", ""),
            "video_url":        video_url,
            "start_time":       start,
            "end_time":         end,
            "duration":         duration,
            "video_path":       out_path if status in ["success", "exists"] else "",
            "audio_path":       os.path.join(BASE_DIR, lang, "audio", f"{clip_id}.wav"),
            "frames_path":      os.path.join(BASE_DIR, lang, "frames", clip_id),
            "download_status":  status if status in ["success", "exists"] else "failed",
            "audio_extracted":  "no",
            "frames_extracted": "no",
            "transcript_done":  "no",
            "fake_audio_done":  "no",
            "features_done":    "no",
            "downloaded_at":    datetime.now().strftime("%Y-%m-%d %H:%M"),
        }

    print(f"\n  {lang}: ✅ {success} new | ⏭ {exists} existing | ❌ {failed} failed")

    # Save tracker after each language (safe)
    with open(TRACKER_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tracker_fields)
        writer.writeheader()
        writer.writerows(all_records.values())
    print(f"  Tracker updated: {TRACKER_PATH}")

# ── Final summary ──────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"ALL LANGUAGES DONE!")
print(f"  New downloads: {total_success}")
print(f"  Already existed: {total_exists}")
print(f"  Failed: {total_failed}")
print(f"  Total tracked: {len(all_records)}")
print(f"\nMaster tracker: {TRACKER_PATH}")
print(f"\nFolder structure:")
for lang in LANGUAGES:
    video_dir = os.path.join(BASE_DIR, lang, "videos")
    if os.path.exists(video_dir):
        count = len(list(Path(video_dir).glob("*.mp4")))
        print(f"  {lang:15s}/videos/  → {count} videos")
