"""
Batch face anonymization on TalkVid frames.
- Detects faces in each frame
- Crops face region
- Anonymizes using a DIFFERENT person's face as conditioning (proper face swap)
- Pastes anonymized face back into original frame
- Saves to dataset/frames_anon/

Usage:
    python run_batch_anon.py
"""

import os
import random
import torch
import face_alignment as fa
from pathlib import Path
from PIL import Image
from diffusers.utils import load_image
from transformers import CLIPImageProcessor, CLIPVisionModel
from diffusers import AutoencoderKL, DDPMScheduler

from src.diffusers.models.referencenet.referencenet_unet_2d_condition import ReferenceNetModel
from src.diffusers.models.referencenet.unet_2d_condition import UNet2DConditionModel
from src.diffusers.pipelines.referencenet.pipeline_referencenet import StableDiffusionReferenceNetPipeline
from utils.extractor import extract_faces
from utils.merger import paste_foreground_onto_background

FRAMES_DIR = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames"
OUT_DIR    = "/media/krishna/5a81cf60-33b9-4686-8d6b-339147b7004c/talkvideos/dataset/frames_anon"
os.makedirs(OUT_DIR, exist_ok=True)

FACE_SIZE         = 512
NUM_STEPS         = 200
GUIDANCE_SCALE    = 4.0
ANON_DEGREE       = 1.25

random.seed(42)

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading models...")
face_model_id = "hkung/face-anon-simple"
clip_model_id = "openai/clip-vit-large-patch14"
vae_model_id  = "stabilityai/sd-vae-ft-mse"

unet = UNet2DConditionModel.from_pretrained(face_model_id, subfolder="unet", use_safetensors=True)
referencenet = ReferenceNetModel.from_pretrained(face_model_id, subfolder="referencenet", use_safetensors=True)
conditioning_referencenet = ReferenceNetModel.from_pretrained(face_model_id, subfolder="conditioning_referencenet", use_safetensors=True)
vae = AutoencoderKL.from_pretrained(vae_model_id, use_safetensors=True)
scheduler = DDPMScheduler(
    beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
    num_train_timesteps=1000, clip_sample=False, prediction_type="v_prediction",
)
feature_extractor = CLIPImageProcessor.from_pretrained(clip_model_id)
image_encoder = CLIPVisionModel.from_pretrained(clip_model_id)

pipe = StableDiffusionReferenceNetPipeline(
    unet=unet,
    referencenet=referencenet,
    conditioning_referencenet=conditioning_referencenet,
    vae=vae,
    feature_extractor=feature_extractor,
    image_encoder=image_encoder,
    scheduler=scheduler,
).to("cuda")

try:
    pipe.enable_xformers_memory_efficient_attention()
    print("xformers enabled.")
except Exception:
    print("xformers not available, using default attention.")

# Face detector
print("Loading face detector...")
face_detector = fa.FaceAlignment(fa.LandmarksType.TWO_D, device="cuda", flip_input=False)
print("Models loaded.\n")

# ── Collect all frames ────────────────────────────────────────────────────────
all_frames = sorted(Path(FRAMES_DIR).glob("*.jpg"))
print(f"Found {len(all_frames)} frames\n")

generator = torch.manual_seed(42)
success, failed, skipped, no_face = 0, 0, 0, 0

for i, frame_path in enumerate(all_frames):
    out_path = os.path.join(OUT_DIR, frame_path.name)

    if os.path.exists(out_path):
        skipped += 1
        continue

    try:
        # Load source image
        src_image = Image.open(str(frame_path)).convert("RGB")

        # Detect faces in source
        face_images, face_matrices = extract_faces(face_detector, src_image, FACE_SIZE)

        if len(face_images) == 0:
            # No face detected — just copy the original
            src_image.save(out_path)
            no_face += 1
            print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → no face, copied original")
            continue

        # Pick a random DIFFERENT frame as conditioning (different identity)
        other_frames = [f for f in all_frames if f.name != frame_path.name]
        cond_path = random.choice(other_frames)
        cond_image = Image.open(str(cond_path)).convert("RGB")

        # Extract a face from the conditioning image too
        cond_faces, _ = extract_faces(face_detector, cond_image, FACE_SIZE)
        if len(cond_faces) == 0:
            # conditioning frame has no face — pick another
            for _ in range(5):
                cond_path = random.choice(other_frames)
                cond_image = Image.open(str(cond_path)).convert("RGB")
                cond_faces, _ = extract_faces(face_detector, cond_image, FACE_SIZE)
                if len(cond_faces) > 0:
                    break

        # Anonymize each detected face
        result_image = src_image
        for face_img, face_mat in zip(face_images, face_matrices):
            # Use conditioning face if available, else fall back to source face
            cond_face = cond_faces[0] if len(cond_faces) > 0 else face_img

            anon_face = pipe(
                source_image=face_img,
                conditioning_image=cond_face,    # ← different identity!
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
                anonymization_degree=ANON_DEGREE,
                width=FACE_SIZE,
                height=FACE_SIZE,
            ).images[0]

            result_image = paste_foreground_onto_background(anon_face, result_image, face_mat)

        result_image.save(out_path)
        success += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → saved (cond: {cond_path.name})")

    except Exception as e:
        failed += 1
        print(f"[{i+1}/{len(all_frames)}] {frame_path.name} → ERROR: {e}")

    if (i + 1) % 50 == 0:
        print(f"\n  Progress: {success} done | {skipped} skipped | {no_face} no-face | {failed} failed\n")

print(f"\nDone!")
print(f"  Success : {success}")
print(f"  No face : {no_face} (copied original)")
print(f"  Skipped : {skipped}")
print(f"  Failed  : {failed}")
print(f"\nAnonymized frames saved to: {OUT_DIR}/")
