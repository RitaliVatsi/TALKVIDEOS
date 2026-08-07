"""
Extract HuBERT features for SafeEar from protocol files.
Uses HuggingFace transformers (no fairseq needed).

Reads:  protocols/train.txt, val.txt, test.txt
Saves:  features/train/, features/val/, features/test/

Install: pip install transformers torch torchaudio
"""

import os
import torch
import torchaudio
import numpy as np
from pathlib import Path
from transformers import HubertModel, Wav2Vec2FeatureExtractor

PROTOCOL_DIR = "./protocols"
FEATURE_DIR  = "./features"
LAYER        = 9       # SafeEar uses layer 9 of HuBERT
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(FEATURE_DIR, exist_ok=True)
print(f"Device: {DEVICE}")

# Load HuBERT from HuggingFace (auto downloads ~360MB on first run)
print("Loading HuBERT model from HuggingFace (downloads on first run)...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(DEVICE).eval()
print("HuBERT loaded.\n")

def extract_hubert(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    waveform = waveform.mean(dim=0).numpy()  # mono, numpy

    inputs = feature_extractor(
        waveform, sampling_rate=16000, return_tensors="pt", padding=True
    )
    input_values = inputs.input_values.to(DEVICE)

    with torch.no_grad():
        outputs = model(input_values, output_hidden_states=True)

    # Use layer 9 hidden state, average over time → shape: (768,)
    hidden = outputs.hidden_states[LAYER]  # (1, T, 768)
    feat = hidden.squeeze(0).mean(dim=0).cpu().numpy()
    return feat

for split in ["train", "val", "test"]:
    protocol_path = os.path.join(PROTOCOL_DIR, f"{split}.txt")
    if not os.path.exists(protocol_path):
        print(f"Skipping {split} — protocol file not found.")
        continue

    out_dir = os.path.join(FEATURE_DIR, split)
    os.makedirs(out_dir, exist_ok=True)

    with open(protocol_path) as f:
        lines = f.readlines()

    print(f"Extracting features for {split} ({len(lines)} samples)...")

    for i, line in enumerate(lines):
        parts = line.strip().split()
        clip_id, label, audio_path = parts[0], parts[1], parts[2]
        out_path = os.path.join(out_dir, f"{clip_id}.npy")

        if os.path.exists(out_path):
            continue

        try:
            feat = extract_hubert(audio_path)
            np.save(out_path, feat)
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(lines)}] done")
        except Exception as e:
            print(f"  ERROR {clip_id}: {e}")

    print(f"  {split} features saved to {out_dir}/\n")

print("Feature extraction complete!")
print(f"Features saved to: {FEATURE_DIR}/")
