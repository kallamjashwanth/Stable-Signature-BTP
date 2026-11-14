
import os
import csv
import time
import torch

from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from ldm.util import instantiate_from_config
from comparison.promts import PROMPTS


# --------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda")

NUM_IMAGES = 10
SEED_START = 42
STEPS = 50
HEIGHT = 512
WIDTH = 512

MODEL_ID = "manojb/stable-diffusion-2-1-base"

CONFIG_PATH = "sd/stable-diffusion-2-1-base/v2-inference.yaml"
VAE_PATH = "models/sd2_vae_stable_signature.pth"

BASE_DIR = "laptop_experiments/optimized/results"
W_DIR = os.path.join(BASE_DIR, "imgs_w")

os.makedirs(W_DIR, exist_ok=True)


# --------------------------------------------------
# 2. CHECK GPU
# --------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)


# --------------------------------------------------
# 3. LOAD STABLE SIGNATURE VAE
# --------------------------------------------------

print("\nLoading Stable Signature VAE...")

config = OmegaConf.load(CONFIG_PATH)

ldm_aef = instantiate_from_config(
    config.model.params.first_stage_config
)

vae_state = torch.load(
    VAE_PATH,
    map_location="cpu",
    weights_only=False
)

ldm_aef.load_state_dict(vae_state, strict=True)
ldm_aef.eval()
ldm_aef.cpu()

print("Stable Signature VAE loaded successfully.")


# --------------------------------------------------
# 4. LOAD DIFFUSION PIPELINE
# --------------------------------------------------

print("\nLoading Stable Diffusion 2.1 pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

# FP16 optimization for U-Net and text encoder
pipe.unet.to(dtype=torch.float16)
pipe.text_encoder.to(dtype=torch.float16)

# Keep the original Diffusers VAE in FP32.
# Its decode function will be replaced by the
# Stable Signature LDM VAE decoder.

pipe.vae.to(dtype=torch.float32)

# Enable native PyTorch scaled dot-product attention
pipe.unet.set_attn_processor(AttnProcessor2_0())

print("U-Net dtype:", next(pipe.unet.parameters()).dtype)
print("Text encoder dtype:", next(pipe.text_encoder.parameters()).dtype)
print("SDPA attention processor enabled.")


# --------------------------------------------------
# 5. SEQUENTIAL CPU OFFLOADING
# --------------------------------------------------

print("\nEnabling sequential CPU offloading...")

pipe.enable_sequential_cpu_offload()


# --------------------------------------------------
# 6. REPLACE VAE DECODE WITH WATERMARKED DECODER
# --------------------------------------------------

print("\nConnecting Stable Signature decoder...")

def watermark_decode(latents, *args, **kwargs):

    # Move the Stable Signature VAE to GPU only
    # when decoding is required.

    ldm_aef.to(DEVICE)

    try:
        with torch.inference_mode():
            decoded = ldm_aef.decode(latents.float())

        return decoded.unsqueeze(0)

    finally:
        ldm_aef.cpu()


pipe.vae.decode = watermark_decode

print("Stable Signature decoder connected.")


# --------------------------------------------------
# 7. GENERATE 10 WATERMARKED IMAGES
# --------------------------------------------------

results = []

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

print("\nStarting optimized generation...")
print("Number of images:", NUM_IMAGES)
print("Inference steps:", STEPS)
print("Resolution:", HEIGHT, "x", WIDTH)

total_start = time.perf_counter()

for i in range(NUM_IMAGES):

    prompt = PROMPTS[i]
    seed = SEED_START + i

    generator = torch.Generator(
        device="cuda"
    ).manual_seed(seed)

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode():

        output = pipe(
            prompt=prompt,
            num_inference_steps=STEPS,
            height=HEIGHT,
            width=WIDTH,
            generator=generator
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    image = output.images[0]

    image_path = os.path.join(
        W_DIR,
        f"img_{i:04d}.png"
    )

    image.save(image_path)

    allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)

    results.append({
        "image": i,
        "seed": seed,
        "prompt": prompt,
        "generation_time_sec": elapsed,
        "peak_allocated_vram_gb": allocated,
        "peak_reserved_vram_gb": reserved,
        "image_path": image_path
    })

    print(
        f"Image {i + 1}/{NUM_IMAGES} | "
        f"Seed: {seed} | "
        f"Time: {elapsed:.2f} sec | "
        f"VRAM: {allocated:.3f} GB"
    )

    del output, image, generator
    torch.cuda.empty_cache()


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

total_time = time.perf_counter() - total_start

csv_path = os.path.join(
    BASE_DIR,
    "optimized_generation_results.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 9. EXPERIMENT SUMMARY
# --------------------------------------------------

average_time = sum(
    r["generation_time_sec"] for r in results
) / NUM_IMAGES

peak_allocated = max(
    r["peak_allocated_vram_gb"] for r in results
)

peak_reserved = max(
    r["peak_reserved_vram_gb"] for r in results
)

print("\n" + "=" * 55)
print("OPTIMIZED EXPERIMENT COMPLETED")
print("=" * 55)

print("Images generated:", len(results))
print(f"Total generation time: {total_time:.2f} sec")
print(f"Average generation time: {average_time:.2f} sec")
print(f"Peak allocated VRAM: {peak_allocated:.3f} GB")
print(f"Peak reserved VRAM: {peak_reserved:.3f} GB")

print("\nImages saved at:", W_DIR)
print("CSV saved at:", csv_path)

print("=" * 55)
