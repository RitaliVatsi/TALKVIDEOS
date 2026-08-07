"""
Generate fake audio using 20 different TTS/VC methods.
Real audio + transcripts → fake audio for each method.

Output structure:
    fake_multi/
        xtts/clip001.wav
        yourtts/clip001.wav
        bark/clip001.wav
        ...

Install:
    pip install TTS bark-voice-clone openvoice
    pip install git+https://github.com/suno-ai/bark.git
    pip install transformers accelerate
    pip install melo-tts
"""

import os
import json
import torch
import torchaudio
import numpy as np
from pathlib import Path

TRANSCRIPT_DIR = "./transcripts"
REAL_AUDIO_DIR = "./audio"
FAKE_DIR       = "./fake_multi"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(FAKE_DIR, exist_ok=True)

# Load transcripts
def load_transcripts():
    transcripts = {}
    for f in Path(TRANSCRIPT_DIR).glob("*.json"):
        with open(f) as fp:
            data = json.load(fp)
            text = data.get("text", "").strip()
            if text:
                transcripts[f.stem] = text
    return transcripts

transcripts = load_transcripts()
print(f"Loaded {len(transcripts)} transcripts\n")

def save_audio(wav, sr, path):
    if isinstance(wav, np.ndarray):
        wav = torch.tensor(wav).float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(path, wav.cpu(), sr)

def already_done(method, clip_id):
    return os.path.exists(os.path.join(FAKE_DIR, method, f"{clip_id}.wav"))

def run_method(method_name, generate_fn):
    out_dir = os.path.join(FAKE_DIR, method_name)
    os.makedirs(out_dir, exist_ok=True)
    success, failed = 0, 0
    for clip_id, text in transcripts.items():
        out_path = os.path.join(out_dir, f"{clip_id}.wav")
        real_audio = os.path.join(REAL_AUDIO_DIR, f"{clip_id}.wav")
        if already_done(method_name, clip_id):
            success += 1
            continue
        try:
            generate_fn(text, real_audio, out_path)
            success += 1
        except Exception as e:
            print(f"  [{method_name}] ERROR {clip_id}: {e}")
            failed += 1
    print(f"  {method_name}: {success} done, {failed} failed")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: XTTS v2 (voice cloning)
# ─────────────────────────────────────────────────────────────────────────────
def method_xtts(text, real_audio, out_path):
    tts.tts_to_file(text=text, speaker_wav=real_audio, language="en", file_path=out_path)

print("=" * 50)
print("METHOD 1: XTTS v2")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
run_method("xtts", method_xtts)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: YourTTS
# ─────────────────────────────────────────────────────────────────────────────
def method_yourtts(text, real_audio, out_path):
    tts.tts_to_file(text=text, speaker_wav=real_audio, language="en-us", file_path=out_path)

print("=" * 50)
print("METHOD 2: YourTTS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/multilingual/multi-dataset/your_tts", gpu=True)
run_method("yourtts", method_yourtts)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: VITS (LJSpeech)
# ─────────────────────────────────────────────────────────────────────────────
def method_vits(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 3: VITS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/vits", gpu=True)
run_method("vits", method_vits)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 4: Glow-TTS
# ─────────────────────────────────────────────────────────────────────────────
def method_glowtts(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 4: Glow-TTS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/glow-tts", gpu=True)
run_method("glowtts", method_glowtts)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 5: Tacotron2
# ─────────────────────────────────────────────────────────────────────────────
def method_tacotron2(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 5: Tacotron2")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/tacotron2-DDC", gpu=True)
run_method("tacotron2", method_tacotron2)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 6: FastPitch
# ─────────────────────────────────────────────────────────────────────────────
def method_fastpitch(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 6: FastPitch")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/fast_pitch", gpu=True)
run_method("fastpitch", method_fastpitch)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 7: Speedy Speech
# ─────────────────────────────────────────────────────────────────────────────
def method_speedyspeech(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 7: Speedy Speech")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/speedy-speech", gpu=True)
run_method("speedyspeech", method_speedyspeech)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 8: VCTK VITS (multi-speaker)
# ─────────────────────────────────────────────────────────────────────────────
def method_vctk(text, real_audio, out_path):
    tts.tts_to_file(text=text, speaker="p225", file_path=out_path)

print("=" * 50)
print("METHOD 8: VCTK-VITS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/vctk/vits", gpu=True)
run_method("vctk_vits", method_vctk)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 9: SpeechT5 (HuggingFace)
# ─────────────────────────────────────────────────────────────────────────────
def method_speecht5(text, real_audio, out_path):
    inputs = processor(text=text, return_tensors="pt").to(DEVICE)
    speech = speecht5_model.generate_speech(
        inputs["input_ids"],
        speaker_embeddings.to(DEVICE),
        vocoder=vocoder
    )
    save_audio(speech.cpu().numpy(), 16000, out_path)

print("=" * 50)
print("METHOD 9: SpeechT5")
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_dataset as hf_load
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
speecht5_model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(DEVICE)
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(DEVICE)
embeddings_dataset = hf_load("Matthijs/cmu-arctic-xvectors", split="validation")
speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)
run_method("speecht5", method_speecht5)
del speecht5_model, vocoder, processor
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 10: Parler-TTS (HuggingFace)
# ─────────────────────────────────────────────────────────────────────────────
def method_parler(text, real_audio, out_path):
    description = "A female speaker with a slightly high-pitched voice delivers her words quite expressively, in a very confined sounding environment with very clear audio quality."
    input_ids = parler_tokenizer(description, return_tensors="pt").input_ids.to(DEVICE)
    prompt_ids = parler_tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
    generation = parler_model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
    audio = generation.cpu().numpy().squeeze()
    save_audio(audio, parler_model.config.sampling_rate, out_path)

print("=" * 50)
print("METHOD 10: Parler-TTS")
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
parler_model = ParlerTTSForConditionalGeneration.from_pretrained("parler-tts/parler-tts-mini-v1").to(DEVICE)
parler_tokenizer = AutoTokenizer.from_pretrained("parler-tts/parler-tts-mini-v1")
run_method("parler_tts", method_parler)
del parler_model, parler_tokenizer
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 11: MMS-TTS (Facebook)
# ─────────────────────────────────────────────────────────────────────────────
def method_mms(text, real_audio, out_path):
    inputs = mms_processor(text=text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = mms_model(**inputs).waveform
    save_audio(output.squeeze(), 16000, out_path)

print("=" * 50)
print("METHOD 11: MMS-TTS")
from transformers import VitsModel, AutoTokenizer
mms_model = VitsModel.from_pretrained("facebook/mms-tts-eng").to(DEVICE)
mms_processor = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
run_method("mms_tts", method_mms)
del mms_model, mms_processor
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 12: Bark (Suno)
# ─────────────────────────────────────────────────────────────────────────────
def method_bark(text, real_audio, out_path):
    audio_array = bark_generate(text, history_prompt="v2/en_speaker_6")
    save_audio(audio_array, BARK_SAMPLE_RATE, out_path)

print("=" * 50)
print("METHOD 12: Bark")
from bark import SAMPLE_RATE as BARK_SAMPLE_RATE, generate_audio as bark_generate, preload_models
preload_models()
run_method("bark", method_bark)
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 13: MeloTTS
# ─────────────────────────────────────────────────────────────────────────────
def method_melo(text, real_audio, out_path):
    speaker_ids = melo_model.hps.data.spk2id
    melo_model.tts_to_file(text, speaker_ids["EN-US"], out_path, speed=1.0)

print("=" * 50)
print("METHOD 13: MeloTTS")
from melo.api import TTS as MeloTTS
melo_model = MeloTTS(language="EN", device=DEVICE)
run_method("melotts", method_melo)
del melo_model
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 14: OpenVoice (voice cloning)
# ─────────────────────────────────────────────────────────────────────────────
def method_openvoice(text, real_audio, out_path):
    from openvoice import se_extractor
    from openvoice.api import ToneColorConverter
    base_speaker_tts.tts(text=text, output_path="/tmp/base_out.wav",
                         speaker="default", language="English", speed=1.0)
    target_se, _ = se_extractor.get_se(real_audio, tone_color_converter, target_dir="/tmp", vad=True)
    src_se = torch.load("checkpoints_v2/base_speakers/ses/en-default.pth", map_location=DEVICE)
    tone_color_converter.convert(audio_src_path="/tmp/base_out.wav",
                                  src_se=src_se, tgt_se=target_se, output_path=out_path)

print("=" * 50)
print("METHOD 14: OpenVoice")
try:
    from openvoice.api import BaseSpeakerTTS, ToneColorConverter
    base_speaker_tts = BaseSpeakerTTS("checkpoints_v2/base_speakers/EN", device=DEVICE)
    base_speaker_tts.load_ckpt("checkpoints_v2/base_speakers/EN/checkpoint.pth")
    tone_color_converter = ToneColorConverter("checkpoints_v2/converter", device=DEVICE)
    tone_color_converter.load_ckpt("checkpoints_v2/converter/checkpoint.pth")
    run_method("openvoice", method_openvoice)
    del base_speaker_tts, tone_color_converter
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  OpenVoice skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 15: Tortoise TTS
# ─────────────────────────────────────────────────────────────────────────────
def method_tortoise(text, real_audio, out_path):
    import torchaudio
    ref_wav, sr = torchaudio.load(real_audio)
    ref_wav = torchaudio.functional.resample(ref_wav, sr, 22050)
    voice_samples = [ref_wav.squeeze()]
    gen = tortoise_tts.tts_with_preset(text, voice_samples=voice_samples,
                                        conditioning_latents=None, preset="fast")
    save_audio(gen.squeeze(), 24000, out_path)

print("=" * 50)
print("METHOD 15: Tortoise TTS")
try:
    from tortoise.api import TextToSpeech
    from tortoise.utils.audio import load_audio
    tortoise_tts = TextToSpeech()
    run_method("tortoise", method_tortoise)
    del tortoise_tts
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  Tortoise skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 16: StyleTTS2
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 50)
print("METHOD 16: StyleTTS2")
try:
    import styletts2
    from styletts2 import tts as styletts2_tts
    def method_styletts2(text, real_audio, out_path):
        wav = styletts2_tts.inference(text, target_voice_path=real_audio, diffusion_steps=10)
        save_audio(np.array(wav), 24000, out_path)
    run_method("styletts2", method_styletts2)
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  StyleTTS2 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 17: VITS2 (via TTS)
# ─────────────────────────────────────────────────────────────────────────────
def method_vits2(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 17: VITS2")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/vits--neon", gpu=True)
run_method("vits2", method_vits2)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 18: FreeVC (Voice Conversion)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 50)
print("METHOD 18: FreeVC")
try:
    vc_model = CoquiTTS(model_name="voice_conversion_models/multilingual/vctk/freevc24", gpu=True)
    real_files = sorted(Path(REAL_AUDIO_DIR).glob("*.wav"))

    out_dir = os.path.join(FAKE_DIR, "freevc")
    os.makedirs(out_dir, exist_ok=True)
    success, failed = 0, 0
    for i, src_path in enumerate(real_files):
        tgt_path = real_files[(i + 1) % len(real_files)]  # use next speaker as target
        out_path = os.path.join(out_dir, f"{src_path.stem}.wav")
        if os.path.exists(out_path):
            success += 1
            continue
        try:
            vc_model.voice_conversion_to_file(
                source_wav=str(src_path),
                target_wav=str(tgt_path),
                file_path=out_path
            )
            success += 1
        except Exception as e:
            print(f"  freevc ERROR {src_path.stem}: {e}")
            failed += 1
    print(f"  freevc: {success} done, {failed} failed")
    del vc_model
    torch.cuda.empty_cache()
except Exception as e:
    print(f"  FreeVC skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 19: OVERFLOW TTS
# ─────────────────────────────────────────────────────────────────────────────
def method_overflow(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 19: OverFlow TTS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/overflow", gpu=True)
run_method("overflow", method_overflow)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 20: NeuralHMM TTS
# ─────────────────────────────────────────────────────────────────────────────
def method_neuralhmm(text, real_audio, out_path):
    tts.tts_to_file(text=text, file_path=out_path)

print("=" * 50)
print("METHOD 20: NeuralHMM TTS")
from TTS.api import TTS as CoquiTTS
tts = CoquiTTS("tts_models/en/ljspeech/neural_hmm", gpu=True)
run_method("neuralhmm", method_neuralhmm)
del tts
torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("ALL METHODS DONE!")
print(f"Fake audio saved to: {FAKE_DIR}/")
print("\nFolders created:")
for d in sorted(os.listdir(FAKE_DIR)):
    count = len(list(Path(os.path.join(FAKE_DIR, d)).glob("*.wav")))
    print(f"  {d}/  → {count} files")
