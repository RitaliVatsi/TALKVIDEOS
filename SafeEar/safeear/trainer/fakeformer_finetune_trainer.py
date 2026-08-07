"""
FakeFormerAudio Fine-tune Trainer (Ensemble)
─────────────────────────────────────────────
Loads SafeEar pretrained weights into FakeFormerAudio's HuBERT +
TransformerClassifier layers. HuBERT+classifier are FROZEN — only
mel_cnn and mel_head are trained.

  Training:   mel_loss only (HuBERT frozen — SafeEar weights preserved)
  Inference:  ensemble score = 0.5 * HuBERT_score + 0.5 * mel_score
"""

import torch
import warnings
warnings.filterwarnings("ignore")
from .safeear_trainer import SafeEarTrainer, get_input, adjust_learning_rate
from ..losses.loss import compute_eer


class FakeFormerFinetuneTrainer(SafeEarTrainer):

    def __init__(self, decouple_model, detect_model, lr_raw_former=1e-4,
                 save_score_path="", pretrained_ckpt=None, **kwargs):
        super().__init__(decouple_model=decouple_model,
                         detect_model=detect_model,
                         lr_raw_former=lr_raw_former,
                         save_score_path=save_score_path,
                         **kwargs)
        if pretrained_ckpt:
            self._load_safear_weights(pretrained_ckpt)

    def _load_safear_weights(self, ckpt_path):
        """Load SafeEar pretrained weights into matching FakeFormerAudio layers."""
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
        print(f"Skipped {len(skipped)} layers (new — random init): {skipped[:5]}")

        # Freeze HuBERT + classifier — SafeEar weights stay untouched
        for name, param in self.detect_model.named_parameters():
            if any(x in name for x in ["hubert_bottleneck", "classifier"]):
                param.requires_grad = False
        frozen = sum(1 for n, p in self.detect_model.named_parameters()
                     if not p.requires_grad)
        print(f"Frozen {frozen} parameter tensors (HuBERT + classifier)")

    def configure_optimizers(self):
        """Only train mel_cnn and mel_head."""
        trainable = [p for p in self.detect_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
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
                x_wav, layers=[0,1,2,3,4,5,6,7]
            )

        if is_train:
            # HuBERT is frozen — only train mel_head with mel loss
            _, _, mel_logits = self.detect_model(
                acoustic_tokens, x_wav=x_wav, return_mel_logits=True
            )
            onehot_target = torch.eye(2).to(self.device)[target, :]
            mel_logits_soft = torch.softmax(mel_logits, dim=-1)
            mel_loss = self.detect_loss(mel_logits_soft, onehot_target)
            return mel_loss, mel_logits_soft, target
        else:
            # Inference: ensemble HuBERT + mel scores
            raw_logits, _, mel_logits = self.detect_model(
                acoustic_tokens, x_wav=x_wav, return_mel_logits=True
            )
            hubert_score = torch.softmax(raw_logits, dim=-1)[:, 0]  # fake prob
            mel_score    = torch.softmax(mel_logits, dim=-1)[:, 0]  # fake prob
            ensemble     = 0.5 * hubert_score + 0.5 * mel_score
            return audio_path, 0, ensemble, target
