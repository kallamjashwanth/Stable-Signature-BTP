
import os
import csv
import time
import torch

from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from comparison.promts import PROMPTS

# ==================================================
# 1. EXPERIMENT CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

NUM_IMAGES = 10
SEED_START = 42
STEPS = 50
HEIGHT = 512
WIDTH = 512

MODEL_ID = "manojb/stable-diffusion-2-1-base"

BASE_DIR = r"E:\Stable-Signature-Results\optimized"
NW_DIR = os.path.join(BASE_DIR, "imgs_nw")

os.makedirs(NW_DIR, exist_ok=True)

# ==================================================
# 2. GPU CHECK
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Precision: FP16 U-Net + FP16 text encoder")
print("Attention: SDPA")
print("Generation: Non-watermarked")
print("Number of images:", NUM_IMAGES)

# ==================================================
# 3. LOAD ORIGINAL DIFFUSERS PIPELINE
# ==================================================

print("\nLoading Stable Diffusion 2.1 pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

# ==================================================
# 4. APPLY OPTIMIZATIONS
# ==================================================

print("\nApplying FP16 optimization...")

# U-Net in FP16
pipe.unet.to(dtype=torch.float16)

# Text encoder in FP16
pipe.text_encoder.to(dtype=torch.float16)

# Original Diffusers VAE remains FP32
pipe.vae.to(dtype=torch.float32)

# Enable native PyTorch SDPA
pipe.unet.set_attn_processor(
    AttnProcessor2_0()
)

print("U-Net dtype:", next(pipe.unet.parameters()).dtype)
print("Text encoder dtype:", next(pipe.text_encoder.parameters()).dtype)
print("VAE dtype:", next(pipe.vae.parameters()).dtype)

# ==================================================
# 5. SEQUENTIAL CPU OFFLOADING
# ==================================================

print("\nEnabling sequential CPU offloading...")

pipe.enable_sequential_cpu_offload()

# ==================================================
# 6. FIX VAE LATENT DTYPE
# ==================================================

print("\nConfiguring FP32 VAE decoding...")

original_vae_decode = pipe.vae.decode


def fp32_vae_decode(latents, *args, **kwargs):

    # Convert FP16 latents to FP32 before
    # passing them into the original FP32 VAE.

    latents = latents.float()

    with torch.inference_mode():

        return original_vae_decode(
            latents,
            *args,
            **kwargs
        )


pipe.vae.decode = fp32_vae_decode

print("FP32 VAE decoding configured.")

# ==================================================
# 7. WARM-UP
# ==================================================

print("\nRunning non-watermarked warm-up...")

warmup_generator = torch.Generator(
    device=DEVICE
).manual_seed(9999)

with torch.inference_mode():

    _ = pipe(
        PROMPTS[0],
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        generator=warmup_generator
    ).images[0]

torch.cuda.synchronize()
torch.cuda.empty_cache()

print("Warm-up completed.")

# ==================================================
# 8. GENERATE NON-WATERMARKED IMAGES
# ==================================================

results = []

print("\nStarting optimized NW generation...")

print("Prompts: First 10 fixed prompts")
print("Seeds:", SEED_START, "to", SEED_START + NUM_IMAGES - 1)
print("Inference steps:", STEPS)
print("Resolution:", HEIGHT, "x", WIDTH)

total_start = time.perf_counter()

for i in range(NUM_IMAGES):

    prompt = PROMPTS[i]
    seed = SEED_START + i

    filename = f"img_{i:04d}.png"

    image_path = os.path.join(
        NW_DIR,
        filename
    )

    # Skip already generated images.
    # This allows safe resumption.

    if (
        os.path.exists(image_path)
        and os.path.getsize(image_path) > 0
    ):

        print(
            f"[{i + 1}/{NUM_IMAGES}] "
            f"Already exists. Skipping: {filename}"
        )

        continue

    generator = torch.Generator(
        device=DEVICE
    ).manual_seed(seed)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        output = pipe(
            prompt=prompt,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=STEPS,
            generator=generator
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    image = output.images[0]

    # Save directly to E drive
    image.save(image_path)

    allocated = (
        torch.cuda.max_memory_allocated(DEVICE)
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.max_memory_reserved(DEVICE)
        / (1024 ** 3)
    )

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

# ==================================================
# 9. SAVE GENERATION RESULTS
# ==================================================

csv_path = os.path.join(
    BASE_DIR,
    "optimized_nw_generation_results.csv"
)

fieldnames = [
    "image",
    "seed",
    "prompt",
    "generation_time_sec",
    "peak_allocated_vram_gb",
    "peak_reserved_vram_gb",
    "image_path"
]

# Append records so previously completed runs
# are not overwritten.

file_exists = os.path.exists(csv_path)

with open(
    csv_path,
    "a",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    if not file_exists:
        writer.writeheader()

    writer.writerows(results)

# ==================================================
# 10. EXPERIMENT SUMMARY
# ==================================================

total_time = time.perf_counter() - total_start

print("\n" + "=" * 60)
print("OPTIMIZED NON-WATERMARKED GENERATION COMPLETED")
print("=" * 60)

print("New images generated:", len(results))

print(
    "Total generation time: {:.2f} sec".format(
        total_time
    )
)

if results:

    average_time = sum(
        r["generation_time_sec"]
        for r in results
    ) / len(results)

    peak_allocated = max(
        r["peak_allocated_vram_gb"]
        for r in results
    )

    peak_reserved = max(
        r["peak_reserved_vram_gb"]
        for r in results
    )

    print(
        "Average generation time: {:.2f} sec".format(
            average_time
        )
    )

    print(
        "Peak allocated VRAM: {:.3f} GB".format(
            peak_allocated
        )
    )

    print(
        "Peak reserved VRAM: {:.3f} GB".format(
            peak_reserved
        )
    )

print("\nNW images saved at:", NW_DIR)
print("CSV saved at:", csv_path)

print("=" * 60)
