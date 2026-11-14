
import os
import csv
import time
import torch
from diffusers import StableDiffusionPipeline
from comparison.promts import PROMPTS

# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")
NUM_IMAGES = 10
SEED_START = 42
STEPS = 50
HEIGHT = 512
WIDTH = 512

MODEL_ID = "manojb/stable-diffusion-2-1-base"

BASE_DIR = "laptop_experiments/baseline/results"
NW_DIR = os.path.join(BASE_DIR, "imgs_nw")

os.makedirs(NW_DIR, exist_ok=True)

# ==================================================
# GPU CHECK
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Precision: FP32")
print("Generation type: Non-watermarked")
print("Images:", NUM_IMAGES)

# ==================================================
# LOAD ORIGINAL DIFFUSERS PIPELINE
# ==================================================

print("\nLoading Stable Diffusion 2.1 FP32 pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

print("Enabling sequential CPU offloading...")
pipe.enable_sequential_cpu_offload()

pipe.unet.eval()
pipe.text_encoder.eval()
pipe.vae.eval()

# IMPORTANT:
# Do NOT replace pipe.vae.decode.
# The original VAE decoder generates non-watermarked images.

# ==================================================
# WARM-UP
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
# GENERATE NON-WATERMARKED IMAGES
# ==================================================

generation_rows = []

seeds = list(range(SEED_START, SEED_START + NUM_IMAGES))

print("\nStarting baseline NW generation...")

for i in range(NUM_IMAGES):

    filename = "img_{:04d}.png".format(i)
    image_path = os.path.join(NW_DIR, filename)

    # Skip images that have already been generated successfully.
    if os.path.exists(image_path) and os.path.getsize(image_path) > 0:
        print("[{}/{}] Already exists. Skipping: {}".format(
            i + 1, NUM_IMAGES, filename
        ))
        continue

    prompt = PROMPTS[i]

    seed = seeds[i]

    filename = "img_{:04d}.png".format(i)
    image_path = os.path.join(NW_DIR, filename)

    generator = torch.Generator(
        device=DEVICE
    ).manual_seed(seed)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    start_time = time.perf_counter()

    with torch.inference_mode():

        image = pipe(
            prompt,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=STEPS,
            generator=generator
        ).images[0]

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    image.save(image_path)

    allocated = (
        torch.cuda.max_memory_allocated(DEVICE)
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.max_memory_reserved(DEVICE)
        / (1024 ** 3)
    )

    generation_rows.append({
        "image_index": i,
        "prompt_index": i,
        "seed": seed,
        "generation_time_s": elapsed,
        "peak_allocated_vram_gib": allocated,
        "peak_reserved_vram_gib": reserved,
        "image_path": image_path
    })

    print(
        "[{}/{}] Seed: {} | Time: {:.2f}s | "
        "VRAM: {:.3f} GiB".format(
            i + 1,
            NUM_IMAGES,
            seed,
            elapsed,
            allocated
        )
    )

# ==================================================
# SAVE RESULTS
# ==================================================

results_path = os.path.join(
    BASE_DIR,
    "baseline_nw_generation_results.csv"
)

with open(results_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(generation_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(generation_rows)

# ==================================================
# SUMMARY
# ==================================================

times = [
    row["generation_time_s"]
    for row in generation_rows
]

print("\n" + "=" * 55)
print("LAPTOP FP32 BASELINE NW GENERATION COMPLETED")
print("=" * 55)

print("Images generated:", NUM_IMAGES)
print("Average generation time:", sum(times) / NUM_IMAGES)
print("Total generation time:", sum(times))

print("\nNW images saved:", NW_DIR)
print("Results saved:", results_path)
