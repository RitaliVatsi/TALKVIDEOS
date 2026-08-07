"""
FakeFormerAudioV2 Trainer
─────────────────────────────────────────────────────────────────────
Trains FakeFormerAudioV2: bidirectional cross-attention between
HuBERT and mel-spectrogram streams.

Strategy:
  - Load SafeEar pretrained weights into hubert_bottleneck + classifier
  - Differential learning rates:
      hubert_bottleneck + classifier  →  LR = 1e-5  (preserve pretrained)
      mel_cnn + cross_attn_fusion     →  LR = 1e-4  (learn from scratch)
  - Always pass raw waveform to enable mel stream
  - Single joint output (cross-attention fused) — not an ensemble
"""

import torch
import warnings
warnings.filterwarnings("ignore")
from .safeear_trainer import SafeEarTrainer, get_input


class FakeFormerV2Trainer(SafeEarTrainer):

    def __init__(self, decouple_model, detect_model, lr_raw_former=1e-4,
                 save_score_path="", pretrained_ckpt=None, **kwargs):
        super().__init__(
            decouple_model=decouple_model,
            detect_model=detect_model,
            lr_raw_former=lr_raw_former,
            save_score_path=save_score_path,
        )
        if pretrained_ckpt:
            self._load_safear_weights(pretrained_ckpt)

    def _load_safear_weights(self, ckpt_path):
        """Load SafeEar pretrained weights into hubert_bottleneck and classifier."""
        print(f"\nLoading SafeEar pretrained weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        safear_weights = {}
        for k, v in state_dict.items():
            if not k.startswith("detect_model."):
                continue
            new_k = k.replace("detect_model.", "")
            new_k = new_k.replace("bottleneck.", "hubert_bottleneck.")
            safear_weights[new_k] = v

        model_state = self.detect_model.state_dict()
        matched, skipped = [], []
        for k, v in safear_weights.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
                matched.append(k)
            else:
                skipped.append(k)

        self.detect_model.load_state_dict(model_state)
        print(f"Loaded {len(matched)} layers from SafeEar checkpoint")
        print(f"Skipped {len(skipped)} new layers (random init): {skipped[:5]}")

    def configure_optimizers(self):
        """Differential LR: low for pretrained layers, high for new layers."""
        pretrained_params, new_params = [], []
        for name, param in self.detect_model.named_parameters():
            if any(x in name for x in ["hubert_bottleneck", "classifier"]):
                pretrained_params.append(param)
            else:
                new_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": pretrained_params, "lr": 1e-5},   # low — preserve SafeEar
            {"params": new_params,        "lr": 1e-4},   # high — learn cross-attn + mel
        ], weight_decay=1e-4)

        n_pretrained = sum(p.numel() for p in pretrained_params)
        n_new        = sum(p.numel() for p in new_params)
        print(f"\nOptimizer groups:")
        print(f"  Pretrained (LR=1e-5): {n_pretrained/1e6:.1f}M params")
        print(f"  New        (LR=1e-4): {n_new/1e6:.1f}M params")
        return optimizer

    def forward(self, batch, is_train=True):
        if is_train:
            x, feat, target = batch
        else:
            if len(batch) == 4:
                x, feat, target, audio_path = batch
            else:
                x, feat, target = batch
                audio_path = None

        x_wav = get_input(x)

        with torch.no_grad():
            self.decouple_model.eval()
            G_x, commit_loss, last_layer, acoustic_tokens = self.decouple_model(
                x_wav, layers=[0, 1, 2, 3, 4, 5, 6, 7]
            )

        # Always pass x_wav — enables mel stream + cross-attention fusion
        logits, feature = self.detect_model(acoustic_tokens, x_wav=x_wav)

        if is_train:
            onehot_target = torch.eye(2).to(self.device)[target, :]
            logits_soft   = torch.softmax(logits, dim=-1)
            loss          = self.detect_loss(logits_soft, onehot_target)
            return loss, logits_soft, target
        else:
            score = torch.softmax(logits, dim=-1)[:, 0]  # fake probability
            return audio_path, 0, score, target
