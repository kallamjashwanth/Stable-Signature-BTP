
import os
import csv
import argparse
import torch
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from comparison.promts import PROMPTS

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["baseline", "optimized"], required=True)
args = parser.parse_args()

MODE = args.mode
DEVICE = "cuda"
NUM_IMAGES = 10
SEEDS = range(42, 52)
STEPS = 50
HEIGHT = WIDTH = 512
MODEL_ID = "manojb/stable-diffusion-2-1-base"

OUT_DIR = f"colab_experiments/{MODE}/N10/imgs_nw"
os.makedirs(OUT_DIR, exist_ok=True)

if any(name.endswith(".png") for name in os.listdir(OUT_DIR)):
    raise RuntimeError(f"Reference folder is not empty: {OUT_DIR}")

print("Mode:", MODE)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

# Load original, non-watermarked Stable Diffusion pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to(DEVICE)

if MODE == "optimized":
    print("Applying FP16 + SDPA + torch.compile")

    pipe.unet.to(torch.float16)
    pipe.text_encoder.to(torch.float16)
    pipe.vae.to(torch.float32)

    pipe.unet.set_attn_processor(AttnProcessor2_0())

    pipe.unet = torch.compile(
        pipe.unet,
        backend="inductor",
        mode="default"
    )

    # Keep VAE in FP32 and cast incoming FP16 latents to FP32
    original_vae_decode = pipe.vae.decode

    def vae_decode_fp32(latents, *args, **kwargs):
        latents = latents.to(dtype=torch.float32)
        return original_vae_decode(latents, *args, **kwargs)

    pipe.vae.decode = vae_decode_fp32


    # Compilation warm-ups, excluded from image generation results
    for warmup_seed in [999, 1000]:
        generator = torch.Generator(device=DEVICE).manual_seed(warmup_seed)

        with torch.inference_mode():
            pipe(
                PROMPTS[0],
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=STEPS,
                generator=generator
            ).images[0]

        torch.cuda.synchronize()

    print("Compilation warm-up completed.")

rows = []

for i, seed in enumerate(SEEDS):
    prompt = PROMPTS[i]
    filename = f"img_{i:04d}.png"
    image_path = os.path.join(OUT_DIR, filename)

    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    torch.cuda.empty_cache()

    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=STEPS,
            generator=generator
        ).images[0]

    image.save(image_path)

    rows.append({
        "image_index": i,
        "prompt_index": i,
        "seed": seed,
        "prompt": prompt,
        "mode": MODE,
        "image_path": image_path
    })

    print(f"[{i+1}/10] Saved {filename} | Seed: {seed}")

manifest = f"colab_experiments/{MODE}/N10/nonwatermarked_reference_manifest.csv"

with open(manifest, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nReference generation completed:", OUT_DIR)
print("Manifest saved:", manifest)
