"""
Prepare TalkVid data for SafeEar training.

Steps:
1. Resamples all audio to 16kHz mono (SafeEar requirement)
2. Generates protocol files (train/val/test splits)
3. Protocol format matches ASVspoof style used by SafeEar:
   <clip_id> <label>   where label: bonafide=real, spoof=fake

Run AFTER fake audio is generated:
    python ../generate_fake_audio.py
    python prepare_data.py
"""

import os
import random
import subprocess
from pathlib import Path

REAL_DIR     = "./data/real"
FAKE_DIR     = "./data/fake"   # 89 XTTS generated WAVs
PROTOCOL_DIR = "./protocols"

TRAIN_RATIO  = 0.7
VAL_RATIO    = 0.15
# TEST_RATIO  = 0.15 (remainder)

random.seed(42)
os.makedirs(PROTOCOL_DIR, exist_ok=True)

# ── Step 1: Resample all audio to 16kHz mono ──────────────────────────────────
def resample(src_dir):
    files = list(Path(src_dir).glob("*.wav"))
    print(f"Resampling {len(files)} files in {src_dir} to 16kHz mono...")
    for f in files:
        tmp = str(f) + ".tmp.wav"
        cmd = [
            "ffmpeg", "-y", "-i", str(f),
            "-ar", "16000", "-ac", "1",
            tmp, "-hide_banner", "-loglevel", "error"
        ]
        ret = subprocess.run(cmd)
        if ret.returncode == 0:
            os.replace(tmp, str(f))
    print("  Done.\n")

resample(REAL_DIR)

fake_files = list(Path(FAKE_DIR).glob("*.wav"))
if fake_files:
    resample(FAKE_DIR)
else:
    print("No fake audio found yet. Run generate_fake_audio.py first, then re-run this script.\n")

# ── Step 2: Build sample list ─────────────────────────────────────────────────
samples = []

for f in sorted(Path(REAL_DIR).glob("*.wav")):
    samples.append((f.stem, "bonafide", str(f)))

for f in sorted(Path(FAKE_DIR).glob("*.wav")):
    samples.append((f.stem, "spoof", str(f)))

print(f"Total samples: {len(samples)}")
print(f"  Real (bonafide): {sum(1 for s in samples if s[1]=='bonafide')}")
print(f"  Fake (spoof):    {sum(1 for s in samples if s[1]=='spoof')}\n")

if len(samples) == 0:
    print("No samples found. Check data/real and data/fake folders.")
    exit(1)

# ── Step 3: Split train / val / test ─────────────────────────────────────────
random.shuffle(samples)
n = len(samples)
n_train = int(n * TRAIN_RATIO)
n_val   = int(n * VAL_RATIO)

train = samples[:n_train]
val   = samples[n_train:n_train + n_val]
test  = samples[n_train + n_val:]

# ── Step 4: Write protocol files ──────────────────────────────────────────────
def write_protocol(split_name, split_samples):
    path = os.path.join(PROTOCOL_DIR, f"{split_name}.txt")
    with open(path, "w") as f:
        for clip_id, label, audio_path in split_samples:
            f.write(f"{clip_id} {label} {audio_path}\n")
    print(f"  {split_name}.txt — {len(split_samples)} samples")

print("Writing protocol files:")
write_protocol("train", train)
write_protocol("val",   val)
write_protocol("test",  test)

print(f"\nProtocol files saved to: {PROTOCOL_DIR}/")
print("\nNext steps:")
print("  1. Generate fake audio:  python ../generate_fake_audio.py")
print("  2. Re-run this script:   python prepare_data.py")
print("  3. Extract features:     python extract_features.py")
print("  4. Train SafeEar:        python train.py")
