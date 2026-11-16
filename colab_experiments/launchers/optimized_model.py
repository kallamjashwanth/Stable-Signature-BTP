
import os
import csv
import time
import argparse
import threading
import subprocess
import statistics

import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config

from comparison.promts import PROMPTS


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

SEED_START = 42
STEPS = 50
HEIGHT = 512
WIDTH = 512

MODEL_ID = "manojb/stable-diffusion-2-1-base"

CONFIG_PATH = "sd/stable-diffusion-2-1-base/v2-inference.yaml"
CHECKPOINT_PATH = "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"
DECODER_PATH = "models/sd2_decoder.pth"


# ==================================================
# GPU POWER MONITOR
# ==================================================

class GPUPowerMonitor:

    def __init__(self, interval=0.2):
        self.interval = interval
        self.readings = []
        self.running = False
        self.thread = None

    def monitor(self):
        while self.running:
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=power.draw",
                        "--format=csv,noheader,nounits"
                    ],
                    stderr=subprocess.DEVNULL
                ).decode().strip()

                if output:
                    power = float(output.splitlines()[0])
                    timestamp = time.perf_counter()
                    self.readings.append((timestamp, power))

            except Exception:
                pass

            time.sleep(self.interval)

    def start(self):
        self.readings = []
        self.running = True

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

        self.thread.start()

    def stop(self):
        self.running = False

        if self.thread:
            self.thread.join()

    def power_between(self, start, end):
        values = [
            power
            for timestamp, power in self.readings
            if start <= timestamp <= end
        ]

        if not values:
            return None

        return statistics.mean(values)


# ==================================================
# UTILITY FUNCTIONS
# ==================================================

def calculate_model_size(*models):

    total_bytes = 0

    for model in models:

        for parameter in model.parameters():
            total_bytes += (
                parameter.numel() * parameter.element_size()
            )

        for buffer in model.buffers():
            total_bytes += (
                buffer.numel() * buffer.element_size()
            )

    return total_bytes / (1024 ** 2)


def save_csv(path, fieldnames, rows):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ==================================================
# ARGUMENTS AND DATASET
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--num_images",
    type=int,
    required=True,
    choices=[10, 100, 500, 1000]
)

args = parser.parse_args()

NUM_IMAGES = args.num_images

if len(PROMPTS) != 100:
    raise ValueError("Expected exactly 100 prompts.")

seeds = list(
    range(SEED_START, SEED_START + NUM_IMAGES)
)

assert len(set(seeds)) == NUM_IMAGES

experiment_prompts = [
    PROMPTS[i % 100]
    for i in range(NUM_IMAGES)
]


# ==================================================
# OUTPUT DIRECTORIES
# ==================================================

BASE_DIR = os.path.join(
    "colab_experiments",
    "optimized",
    "N{}".format(NUM_IMAGES)
)

W_DIR = os.path.join(BASE_DIR, "imgs_w")

os.makedirs(W_DIR, exist_ok=True)


# ==================================================
# LOAD STABLE SIGNATURE LDM MODEL
# ==================================================

print("\nLoading base SD2 configuration...")

config = OmegaConf.load(CONFIG_PATH)

# PyTorch 2.6 changed torch.load's default weights_only.
# This compatibility wrapper is used only for the trusted
# local original LDM checkpoint.

original_torch_load = torch.load


def torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return original_torch_load(*args, **kwargs)


torch.load = torch_load_compat

try:

    ldm_ae = load_model_from_config(
        config,
        CHECKPOINT_PATH
    )

finally:

    torch.load = original_torch_load


ldm_aef = ldm_ae.first_stage_model

ldm_aef.eval()
ldm_aef.to(device=DEVICE, dtype=torch.float32)


# ==================================================
# LOAD STABLE SIGNATURE DECODER
# ==================================================

print("\nLoading Stable Signature decoder...")

state_dict = torch.load(
    DECODER_PATH,
    map_location="cpu",
    weights_only=True
)

incompatible = ldm_aef.load_state_dict(
    state_dict,
    strict=False
)

missing = [
    key for key in incompatible.missing_keys
    if key.startswith("decoder.")
]

unexpected = [
    key for key in incompatible.unexpected_keys
    if key.startswith("decoder.")
]

print("Missing decoder keys:", len(missing))
print("Unexpected decoder keys:", len(unexpected))

if missing or unexpected:
    raise RuntimeError(
        "Stable Signature decoder compatibility failed."
    )


# ==================================================
# LOAD DIFFUSERS PIPELINE
# ==================================================

print("\nLoading Diffusers pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to(DEVICE)


# ==================================================
# APPLY FP16 + NATIVE SDPA
# ==================================================

print("\nApplying FP16 optimization...")

pipe.unet.to(dtype=torch.float16)
pipe.text_encoder.to(dtype=torch.float16)

pipe.vae.to(dtype=torch.float32)

ldm_aef.to(
    device=DEVICE,
    dtype=torch.float32
)


# ==================================================
# FP32 VAE DECODE WRAPPER
# ==================================================

original_vae_decode = pipe.vae.decode


def vae_decode_fp32(latents, *args, **kwargs):

    return original_vae_decode(
        latents.float(),
        *args,
        **kwargs
    )


pipe.vae.decode = vae_decode_fp32


# ==================================================
# VERIFY PRECISION AND SDPA
# ==================================================

processors = set(
    type(processor).__name__
    for processor in pipe.unet.attn_processors.values()
)

print("\n========== CONFIGURATION VERIFICATION ==========")

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

print("Attention processors:", processors)

print("U-Net dtype:", next(pipe.unet.parameters()).dtype)
print("Text encoder dtype:", next(pipe.text_encoder.parameters()).dtype)
print("VAE dtype:", next(pipe.vae.parameters()).dtype)
print("LDM decoder dtype:", next(ldm_aef.parameters()).dtype)

if processors != {"AttnProcessor2_0"}:
    raise RuntimeError("Native SDPA is not active.")

if next(pipe.unet.parameters()).dtype != torch.float16:
    raise RuntimeError("U-Net is not FP16.")

if next(pipe.text_encoder.parameters()).dtype != torch.float16:
    raise RuntimeError("Text encoder is not FP16.")

if next(pipe.vae.parameters()).dtype != torch.float32:
    raise RuntimeError("VAE is not FP32.")

if next(ldm_aef.parameters()).dtype != torch.float32:
    raise RuntimeError("LDM decoder is not FP32.")

print("All configuration checks passed.")


# ==================================================
# APPLY TORCH.COMPILE
# ==================================================

print("\nApplying torch.compile() to U-Net...")

compile_start = time.perf_counter()

pipe.unet = torch.compile(
    pipe.unet,
    backend="inductor",
    mode="default"
)

torch.cuda.synchronize()

compile_wrapper_time = (
    time.perf_counter() - compile_start
)

print("torch.compile() wrapper created.")


# ==================================================
# ACTIVATE WATERMARKED DECODER
# ==================================================

def watermark_decode(latents, *args, **kwargs):

    return ldm_aef.decode(
        latents.float()
    ).unsqueeze(0)


# Important: compilation warm-up must use the
# watermarked decoding path, just like benchmarking.

pipe.vae.decode = watermark_decode


# ==================================================
# COMPILATION AND WARM-UP
# ==================================================

print("\nStarting watermarked compilation and warm-up...")

torch.cuda.empty_cache()
torch.cuda.synchronize()

warmup_start = time.perf_counter()

warmup_generator = torch.Generator(
    device=DEVICE
).manual_seed(999)

with torch.inference_mode():

    _ = pipe(
        experiment_prompts[0],
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        generator=warmup_generator
    ).images[0]

torch.cuda.synchronize()

first_warmup_time = (
    time.perf_counter() - warmup_start
)

print(
    "First compilation/warm-up: {:.2f} seconds".format(
        first_warmup_time
    )
)

# Second warm-up after compilation.

second_warmup_start = time.perf_counter()

warmup_generator = torch.Generator(
    device=DEVICE
).manual_seed(1000)

with torch.inference_mode():

    _ = pipe(
        experiment_prompts[0],
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=STEPS,
        generator=warmup_generator
    ).images[0]

torch.cuda.synchronize()

second_warmup_time = (
    time.perf_counter() - second_warmup_start
)

total_warmup_time = (
    first_warmup_time + second_warmup_time
)

print(
    "Second warm-up: {:.2f} seconds".format(
        second_warmup_time
    )
)

print(
    "Total compilation/warm-up time: {:.2f} seconds".format(
        total_warmup_time
    )
)


# ==================================================
# MODEL SIZE
# ==================================================

MODEL_SIZE_MB = calculate_model_size(
    pipe.unet,
    pipe.text_encoder,
    pipe.vae,
    ldm_aef
)

print(
    "Loaded model parameter/buffer size: {:.2f} MB".format(
        MODEL_SIZE_MB
    )
)


# ==================================================
# WATERMARKED GENERATION BENCHMARK
# ==================================================

generation_rows = []

power_monitor = GPUPowerMonitor(interval=0.2)

print("\nStarting optimized watermarked generation...")

power_monitor.start()

try:

    for i, (prompt, seed) in enumerate(
        zip(experiment_prompts, seeds)
    ):

        filename = "img_{:04d}.png".format(i)

        image_path = os.path.join(
            W_DIR,
            filename
        )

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

        # Save image outside inference timing.
        image.save(image_path)

        allocated = (
            torch.cuda.max_memory_allocated(DEVICE)
            / (1024 ** 3)
        )

        reserved = (
            torch.cuda.max_memory_reserved(DEVICE)
            / (1024 ** 3)
        )

        image_power = power_monitor.power_between(
            start_time,
            end_time
        )

        image_energy = (
            image_power * elapsed
            if image_power is not None
            else None
        )

        generation_rows.append({

            "image_index": i,
            "prompt_index": i % 100,
            "seed": seed,
            "generation_time_s": elapsed,
            "peak_allocated_vram_gib": allocated,
            "peak_reserved_vram_gib": reserved,
            "average_gpu_power_w": image_power,
            "energy_j": image_energy,
            "image_path": image_path

        })

        print(
            "[{}/{}] Seed: {} | Time: {:.4f}s | "
            "Allocated: {:.4f} GiB | Power: {}".format(
                i + 1,
                NUM_IMAGES,
                seed,
                elapsed,
                allocated,
                "{:.2f} W".format(image_power)
                if image_power is not None
                else "Unavailable"
            )
        )

finally:

    power_monitor.stop()

    torch.cuda.synchronize()

    pipe.vae.decode = vae_decode_fp32


# ==================================================
# SAVE INDIVIDUAL RESULTS
# ==================================================

results_path = os.path.join(
    BASE_DIR,
    "optimized_generation_results.csv"
)

save_csv(
    results_path,
    [
        "image_index",
        "prompt_index",
        "seed",
        "generation_time_s",
        "peak_allocated_vram_gib",
        "peak_reserved_vram_gib",
        "average_gpu_power_w",
        "energy_j",
        "image_path"
    ],
    generation_rows
)


# ==================================================
# CUMULATIVE SUMMARIES: 100, 500, 1000
# ==================================================

summary_rows = []

for count in [10, 100, 500, 1000]:

    if count > NUM_IMAGES:
        continue

    rows = generation_rows[:count]

    times = [
        row["generation_time_s"]
        for row in rows
    ]

    allocated = [
        row["peak_allocated_vram_gib"]
        for row in rows
    ]

    reserved = [
        row["peak_reserved_vram_gib"]
        for row in rows
    ]

    valid_energy_rows = [
        row for row in rows
        if row["average_gpu_power_w"] is not None
        and row["energy_j"] is not None
    ]

    total_time = sum(times)

    total_energy = sum(
        row["energy_j"]
        for row in valid_energy_rows
    )

    valid_power_time = sum(
        row["generation_time_s"]
        for row in valid_energy_rows
    )

    if valid_power_time > 0:

        average_power = (
            total_energy / valid_power_time
        )

        energy_per_image = (
            total_energy / count
        )

    else:

        average_power = None
        energy_per_image = None

    summary_rows.append({

        "N": count,

        "Version": "PyTorch 2.6 + SDPA + FP16 + torch.compile",

        "Time_per_image_s": statistics.mean(times),

        "Total_generation_time_s": total_time,

        "Throughput_images_per_s": count / total_time,

        "Average_VRAM_GiB": statistics.mean(allocated),

        "Peak_VRAM_GiB": max(allocated),

        "Average_reserved_VRAM_GiB": statistics.mean(reserved),

        "Peak_reserved_VRAM_GiB": max(reserved),

        "Model_size_MB": MODEL_SIZE_MB,

        "Average_GPU_power_W": average_power,

        "Energy_per_image_J": energy_per_image,

        "Compilation_wrapper_time_s": compile_wrapper_time,

        "First_compilation_warmup_time_s": first_warmup_time,

        "Second_warmup_time_s": second_warmup_time,

        "Total_compilation_warmup_time_s": total_warmup_time

    })


# ==================================================
# SAVE SUMMARY
# ==================================================

summary_path = os.path.join(
    BASE_DIR,
    "optimized_generation_summary.csv"
)

save_csv(
    summary_path,
    list(summary_rows[0].keys()),
    summary_rows
)


# ==================================================
# FINAL REPORT
# ==================================================

print("\n" + "=" * 65)
print("OPTIMIZED WATERMARKED GENERATION COMPLETED")
print("=" * 65)

for row in summary_rows:

    print("\nRESULT FOR N = {}".format(row["N"]))

    for key, value in row.items():
        print("{}: {}".format(key, value))


print("\nWatermarked images:", W_DIR)
print("Individual results:", results_path)
print("Cumulative summary:", summary_path)

print(
    "\nSuccessfully generated {} optimized watermarked images.".format(
        NUM_IMAGES
    )
)
