
import os
import csv
import time
import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config


# ==================================================
# 1. CONFIGURATION
# ==================================================

device = torch.device("cuda")
steps = 50

prompts = [
    "A cat drinking water beside a window.",
    "A golden retriever running through a green park.",
    "A red bicycle leaning against a brick wall.",
    "A small wooden boat floating on a calm lake.",
    "A bowl of fresh apples on a kitchen table.",
    "A mountain village surrounded by clouds.",
    "A sunflower field under a blue sky.",
    "A vintage train crossing a stone bridge.",
    "A white horse standing in a meadow.",
    "A modern house surrounded by tall trees."
]

seeds = list(range(42, 52))

model_id = "manojb/stable-diffusion-2-1-base"

base_dir = "optimization/FP16/benchmark/generation"

# Separate FP16 output directory
output_base = os.path.join(base_dir, "output_fp16")

image_dir = os.path.join(output_base, "imgs_w")
os.makedirs(image_dir, exist_ok=True)

csv_path = os.path.join(
    output_base, "fp16_generation_results.csv"
)

summary_path = os.path.join(
    output_base, "fp16_generation_summary.csv"
)

ldm_config_path = "sd/stable-diffusion-2-1-base/v2-inference.yaml"

ldm_checkpoint_path = (
    "sd/stable-diffusion-2-1-base/"
    "v2-1_512-ema-pruned.ckpt"
)

decoder_path = "models/sd2_decoder.pth"


# ==================================================
# 2. LOAD LDM / AEF IN FP32
# ==================================================

print("\nLoading LDM model...")

config = OmegaConf.load(ldm_config_path)

ldm_ae = load_model_from_config(
    config,
    ldm_checkpoint_path
)

ldm_aef = ldm_ae.first_stage_model

ldm_aef = ldm_aef.to(
    device=device,
    dtype=torch.float32
)

ldm_aef.eval()

# Load Stable Signature decoder weights
state_dict = torch.load(
    decoder_path,
    map_location="cpu"
)

incompatible = ldm_aef.load_state_dict(
    state_dict,
    strict=False
)

missing = [
    k for k in incompatible.missing_keys
    if k.startswith("decoder.")
]

unexpected = [
    k for k in incompatible.unexpected_keys
    if k.startswith("decoder.")
]

if missing or unexpected:
    raise RuntimeError(
        "Stable Signature decoder compatibility check failed."
    )


# ==================================================
# 3. LOAD STABLE DIFFUSION PIPELINE
# ==================================================

print("\nLoading Stable Diffusion pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    model_id
).to(device)


# ==================================================
# 4. MIXED PRECISION CONFIGURATION
# ==================================================

print("\nApplying FP16 optimization...")

# Only U-Net and Text Encoder are FP16
pipe.unet.to(dtype=torch.float16)
pipe.text_encoder.to(dtype=torch.float16)

# Keep VAE in FP32
pipe.vae.to(dtype=torch.float32)


# ==================================================
# 5. LDM / AEF DECODER OVERRIDE
# ==================================================

original_vae_decode = pipe.vae.decode


def fp32_ldm_decode(x, *args, **kwargs):

    # U-Net produces FP16 latents.
    # Convert them to FP32 before LDM/AEF decoding.
    x = x.to(dtype=torch.float32)

    with torch.inference_mode():
        decoded = ldm_aef.decode(x)

    return decoded.unsqueeze(0)


pipe.vae.decode = fp32_ldm_decode


# ==================================================
# 6. PRECISION VERIFICATION
# ==================================================

print("\nPrecision verification:")

print(
    "U-Net:",
    next(pipe.unet.parameters()).dtype
)

print(
    "Text Encoder:",
    next(pipe.text_encoder.parameters()).dtype
)

print(
    "VAE:",
    next(pipe.vae.parameters()).dtype
)

print(
    "LDM AEF:",
    next(ldm_aef.parameters()).dtype
)


assert next(pipe.unet.parameters()).dtype == torch.float16
assert next(pipe.text_encoder.parameters()).dtype == torch.float16
assert next(pipe.vae.parameters()).dtype == torch.float32
assert next(ldm_aef.parameters()).dtype == torch.float32


# ==================================================
# 7. GENERATION AND MEASUREMENT FUNCTION
# ==================================================

def generate_and_measure(
    prompt,
    seed,
    save_path,
    record=True
):

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)

    torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        image = pipe(
            prompt,
            num_inference_steps=steps,
            generator=generator
        ).images[0]

    torch.cuda.synchronize()

    end = time.perf_counter()

    elapsed = end - start

    peak_allocated = (
        torch.cuda.max_memory_allocated(device)
        / (1024 ** 3)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(device)
        / (1024 ** 3)
    )

    if record:
        image.save(save_path)

    return (
        elapsed,
        peak_allocated,
        peak_reserved
    )


# ==================================================
# 8. WARM-UP
# ==================================================

print("\nRunning FP16 warm-up...")

warmup_time, warmup_allocated, warmup_reserved = (
    generate_and_measure(
        prompts[0],
        999,
        "",
        record=False
    )
)

torch.cuda.synchronize()
torch.cuda.empty_cache()

print("\nWarm-up completed.")

print(
    "Warm-up time:",
    round(warmup_time, 4),
    "seconds"
)

print(
    "Warm-up peak allocated:",
    round(warmup_allocated, 4),
    "GB"
)

print(
    "Warm-up peak reserved:",
    round(warmup_reserved, 4),
    "GB"
)


# ==================================================
# 9. GENERATE 10 WATERMARKED IMAGES
# ==================================================

results = []

print("\nStarting FP16 generation benchmark...")

for i, (prompt, seed) in enumerate(
    zip(prompts, seeds)
):

    filename = f"img_{i:02d}.png"

    save_path = os.path.join(
        image_dir,
        filename
    )

    print(
        f"\n[{i + 1}/10] Generating {filename}"
    )

    print("Seed:", seed)

    elapsed, allocated, reserved = (
        generate_and_measure(
            prompt,
            seed,
            save_path
        )
    )

    print(
        "Generation time:",
        round(elapsed, 4),
        "seconds"
    )

    print(
        "Peak allocated VRAM:",
        round(allocated, 4),
        "GB"
    )

    print(
        "Peak reserved VRAM:",
        round(reserved, 4),
        "GB"
    )

    results.append([
        filename,
        seed,
        elapsed,
        allocated,
        reserved
    ])


# ==================================================
# 10. SAVE INDIVIDUAL RESULTS
# ==================================================

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "image_name",
        "seed",
        "generation_time_sec",
        "peak_allocated_vram_gb",
        "peak_reserved_vram_gb"
    ])

    writer.writerows(results)


# ==================================================
# 11. CALCULATE SUMMARY
# ==================================================

avg_time = sum(
    row[2] for row in results
) / len(results)

max_allocated = max(
    row[3] for row in results
)

max_reserved = max(
    row[4] for row in results
)


with open(summary_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "average_generation_time_sec",
        "maximum_peak_allocated_vram_gb",
        "maximum_peak_reserved_vram_gb"
    ])

    writer.writerow([
        avg_time,
        max_allocated,
        max_reserved
    ])


# ==================================================
# 12. RESTORE ORIGINAL VAE DECODE
# ==================================================

pipe.vae.decode = original_vae_decode


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

print("\n======================================")

print("FP16 GENERATION BENCHMARK COMPLETED")

print("======================================")

print(
    "Average generation time:",
    round(avg_time, 4),
    "seconds/image"
)

print(
    "Maximum peak allocated VRAM:",
    round(max_allocated, 4),
    "GB"
)

print(
    "Maximum peak reserved VRAM:",
    round(max_reserved, 4),
    "GB"
)

print("\nGenerated images:", image_dir)

print("Individual results:", csv_path)

print("Summary results:", summary_path)
