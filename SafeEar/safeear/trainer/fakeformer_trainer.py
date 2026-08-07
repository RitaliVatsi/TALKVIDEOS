"""
FakeFormerAudio Trainer
- Extends SafeEarTrainer to also pass raw waveform to FakeFormerAudio
- This enables the mel-spectrogram stream in addition to HuBERT features
"""

import torch
import warnings
warnings.filterwarnings("ignore")
from .safeear_trainer import SafeEarTrainer, get_input, adjust_learning_rate
from ..losses.loss import compute_eer


class FakeFormerTrainer(SafeEarTrainer):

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

        # Pass both acoustic_tokens AND raw waveform to FakeFormerAudio
        raw_logits, raw_feature = self.detect_model(acoustic_tokens, x_wav=x_wav)

        if is_train:
            onehot_target = torch.eye(2).to(self.device)[target, :]
            raw_logits = torch.softmax(raw_logits, dim=-1)
            raw_former_loss_ = self.detect_loss(raw_logits, onehot_target)
            return raw_former_loss_, raw_logits, target
        else:
            raw_logits = torch.softmax(raw_logits, dim=-1)[:, 0]
            raw_former_loss_ = 0
            return audio_path, raw_former_loss_, raw_logits, target
