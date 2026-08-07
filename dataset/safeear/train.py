"""
Train SafeEar-style audio deepfake detector on TalkVid English data.

Input:  features/ (HuBERT embeddings) + protocols/
Output: checkpoints/best_model.pt

Architecture: simple MLP classifier on top of HuBERT avg features
(matches SafeEar's acoustic feature-based detection approach)
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

FEATURE_DIR    = "./features"
PROTOCOL_DIR   = "./protocols"
CHECKPOINT_DIR = "./checkpoints"
EPOCHS         = 50
BATCH_SIZE     = 32
LR             = 1e-4
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
print(f"Device: {DEVICE}\n")

# ── Dataset ───────────────────────────────────────────────────────────────────
class AudioFakeDataset(Dataset):
    def __init__(self, split):
        self.samples = []
        protocol = os.path.join(PROTOCOL_DIR, f"{split}.txt")
        feat_dir = os.path.join(FEATURE_DIR, split)

        with open(protocol) as f:
            for line in f:
                parts = line.strip().split()
                clip_id, label = parts[0], parts[1]
                feat_path = os.path.join(feat_dir, f"{clip_id}.npy")
                if os.path.exists(feat_path):
                    self.samples.append((feat_path, 0 if label == "bonafide" else 1))

        print(f"  {split}: {len(self.samples)} samples "
              f"(real={sum(1 for _,l in self.samples if l==0)}, "
              f"fake={sum(1 for _,l in self.samples if l==1)})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feat_path, label = self.samples[idx]
        feat = np.load(feat_path).astype(np.float32)
        return torch.tensor(feat), torch.tensor(label, dtype=torch.long)

# ── Model ─────────────────────────────────────────────────────────────────────
class SafeEarClassifier(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading datasets...")
train_ds = AudioFakeDataset("train")
val_ds   = AudioFakeDataset("val")
test_ds  = AudioFakeDataset("test")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

# ── Train ─────────────────────────────────────────────────────────────────────
model = SafeEarClassifier().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

best_val_acc = 0.0

print(f"\nTraining for {EPOCHS} epochs...\n")
for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    train_loss, correct, total = 0, 0, 0
    for feats, labels in train_loader:
        feats, labels = feats.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(feats)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total

    # Validate
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for feats, labels in val_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            out = model(feats)
            val_correct += (out.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total if val_total > 0 else 0

    print(f"Epoch {epoch:3d}/{EPOCHS} | "
          f"Loss: {train_loss/len(train_loader):.4f} | "
          f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")
        torch.save(model.state_dict(), ckpt)
        print(f"  -> Saved best model (val_acc={val_acc:.4f})")

# ── Test ──────────────────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, "best_model.pt")))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for feats, labels in test_loader:
        feats = feats.to(DEVICE)
        out = model(feats)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
test_acc = (all_preds == all_labels).mean()

print(f"Test Accuracy: {test_acc:.4f}")
print(f"Real correct:  {((all_preds==0) & (all_labels==0)).sum()} / {(all_labels==0).sum()}")
print(f"Fake correct:  {((all_preds==1) & (all_labels==1)).sum()} / {(all_labels==1).sum()}")
print(f"\nBest model saved to: {CHECKPOINT_DIR}/best_model.pt")
