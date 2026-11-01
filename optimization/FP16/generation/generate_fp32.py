import os
import csv
import time
import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config


# --------------------------------------------------
# Configuration
# --------------------------------------------------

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

base_dir = "optimization/FP16/benchmark/generation"
output_dir = os.path.join(base_dir, "output", "imgs_w")
os.makedirs(output_dir, exist_ok=True)

csv_path = os.path.join(base_dir, "output", "fp32_generation_results.csv")
summary_path = os.path.join(base_dir, "output", "fp32_generation_summary.csv")


# --------------------------------------------------
# Load LDM and AEF in FP32
# --------------------------------------------------

print("Loading LDM model...")

config = OmegaConf.load(
    "sd/stable-diffusion-2-1-base/v2-inference.yaml"
)

ldm_ae = load_model_from_config(
    config,
    "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"
)

ldm_aef = ldm_ae.first_stage_model
ldm_aef.eval()

state_dict = torch.load(
    "models/sd2_decoder.pth",
    map_location="cpu"
)

incompatible = ldm_aef.load_state_dict(state_dict, strict=False)

missing = [
    k for k in incompatible.missing_keys
    if k.startswith("decoder.")
]
unexpected = [
    k for k in incompatible.unexpected_keys
    if k.startswith("decoder.")
]

if missing or unexpected:
    raise RuntimeError("Decoder compatibility check failed.")


# --------------------------------------------------
# Load Diffusers pipeline in FP32
# --------------------------------------------------

print("Loading FP32 Stable Diffusion pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    "manojb/stable-diffusion-2-1-base"
).to(device)

original_vae_decode = pipe.vae.decode

pipe.vae.decode = (
    lambda x, *args, **kwargs:
    ldm_aef.decode(x).unsqueeze(0)
)


# --------------------------------------------------
# Generation and Benchmark Function
# --------------------------------------------------

def generate_and_measure(prompt, seed, save_path, record=True):

    generator = torch.Generator(device=device).manual_seed(seed)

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
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    )

    if record:
        image.save(save_path)

    return elapsed, peak_allocated, peak_reserved


# --------------------------------------------------
# Warm-up (not included in results)
# --------------------------------------------------

print("\nRunning warm-up generation...")

warmup_time, warmup_allocated, warmup_reserved = generate_and_measure(
    prompts[0],
    999,
    "",
    record=False
)

torch.cuda.synchronize()
torch.cuda.empty_cache()

print("Warm-up completed.")
print("Warm-up time:", round(warmup_time, 3), "seconds")
print("Warm-up peak allocated:", round(warmup_allocated, 3), "GB")
print("Warm-up peak reserved:", round(warmup_reserved, 3), "GB")


# --------------------------------------------------
# Benchmark 10 Watermarked Images
# --------------------------------------------------

results = []

for i, (prompt, seed) in enumerate(zip(prompts, seeds)):

    filename = f"img_{i:02d}.png"
    save_path = os.path.join(output_dir, filename)

    print(f"\n[{i + 1}/10] Generating {filename}")
    print("Seed:", seed)

    elapsed, allocated, reserved = generate_and_measure(
        prompt,
        seed,
        save_path
    )

    print("Generation time:", round(elapsed, 4), "seconds")
    print("Peak allocated VRAM:", round(allocated, 4), "GB")
    print("Peak reserved VRAM:", round(reserved, 4), "GB")

    results.append([
        filename,
        seed,
        elapsed,
        allocated,
        reserved
    ])


# --------------------------------------------------
# Save Individual Results
# --------------------------------------------------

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


# --------------------------------------------------
# Calculate Summary
# --------------------------------------------------

avg_time = sum(row[2] for row in results) / len(results)
max_allocated = max(row[3] for row in results)
max_reserved = max(row[4] for row in results)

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


# --------------------------------------------------
# Restore Original Decoder
# --------------------------------------------------

pipe.vae.decode = original_vae_decode

print("\nFP32 WATERMARKED GENERATION BENCHMARK COMPLETED")
print("Average generation time:", round(avg_time, 4), "seconds/image")
print("Maximum peak allocated VRAM:", round(max_allocated, 4), "GB")
print("Maximum peak reserved VRAM:", round(max_reserved, 4), "GB")
print("Individual results:", csv_path)
print("Summary:", summary_path)