
import os
import csv
import time
import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from ldm.util import instantiate_from_config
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

CONFIG_PATH = "sd/stable-diffusion-2-1-base/v2-inference.yaml"
VAE_PATH = "models/sd2_vae_stable_signature.pth"

BASE_DIR = "laptop_experiments/baseline/results"
W_DIR = os.path.join(BASE_DIR, "imgs_w")

os.makedirs(W_DIR, exist_ok=True)

# ==================================================
# GPU CHECK
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Precision: FP32")
print("Images:", NUM_IMAGES)

# ==================================================
# LOAD ORIGINAL VAE + STABLE SIGNATURE DECODER
# ==================================================

print("\nLoading original VAE architecture...")

config = OmegaConf.load(CONFIG_PATH)

ldm_aef = instantiate_from_config(
    config.model.params.first_stage_config
)

state_dict = torch.load(
    VAE_PATH,
    map_location="cpu"
)

result = ldm_aef.load_state_dict(
    state_dict,
    strict=True
)

ldm_aef.eval()
ldm_aef.cpu()

print("Original VAE weights loaded.")
print("Stable Signature decoder loaded.")
print("VAE keys:", len(state_dict))

del state_dict

# ==================================================
# LOAD ORIGINAL DIFFUSERS PIPELINE
# ==================================================

print("\nLoading Stable Diffusion 2.1 FP32 pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
)

# Sequential CPU offloading:
# Only the required model component is moved to GPU.

print("\nEnabling sequential CPU offloading...")

pipe.enable_sequential_cpu_offload()

pipe.unet.eval()
pipe.text_encoder.eval()
pipe.vae.eval()

# ==================================================
# APPLY STABLE SIGNATURE DECODER
# ==================================================

original_vae_decode = pipe.vae.decode


def watermark_decode(latents, *args, **kwargs):

    # Move original Stable Signature VAE to GPU
    ldm_aef.to(DEVICE)

    try:
        with torch.inference_mode():
            decoded = ldm_aef.decode(latents)

        return decoded.unsqueeze(0)

    finally:
        # Return VAE weights to CPU after decoding
        ldm_aef.cpu()


pipe.vae.decode = watermark_decode

# ==================================================
# WARM-UP
# ==================================================

print("\nRunning one watermarked warm-up...")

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
# GENERATION BENCHMARK
# ==================================================

generation_rows = []

seeds = list(range(SEED_START, SEED_START + NUM_IMAGES))

print("\nStarting baseline generation...")

for i in range(NUM_IMAGES):

    prompt = PROMPTS[i % len(PROMPTS)]
    seed = seeds[i]

    filename = "img_{:04d}.png".format(i)
    image_path = os.path.join(W_DIR, filename)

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

    end_time = time.perf_counter()

    elapsed = end_time - start_time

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
    "baseline_generation_results.csv"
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

allocated = [
    row["peak_allocated_vram_gib"]
    for row in generation_rows
]

print("\n" + "=" * 55)
print("LAPTOP FP32 BASELINE COMPLETED")
print("=" * 55)

print("Images generated:", NUM_IMAGES)
print("Average generation time:", sum(times) / NUM_IMAGES)
print("Total generation time:", sum(times))
print("Peak allocated VRAM:", max(allocated), "GiB")

print("\nImages saved:", W_DIR)
print("Results saved:", results_path)

# Restore original method
pipe.vae.decode = original_vae_decode
