
import os
import time
import csv
import torch

from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config


# ============================================================
# 1. CONFIGURATION
# ============================================================

device = torch.device("cuda")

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
steps = 50

output_dir = (
    "optimization/PyTorch26_SDPA_FP16_ChannelsLast/"
    "generation/output"
)

nw_dir = os.path.join(output_dir, "imgs_nw")
w_dir = os.path.join(output_dir, "imgs_w")

os.makedirs(nw_dir, exist_ok=True)
os.makedirs(w_dir, exist_ok=True)


# ============================================================
# 2. LOAD STABLE SIGNATURE DECODER
# ============================================================

print("\nLoading base SD2 configuration...")

config = OmegaConf.load(
    "sd/stable-diffusion-2-1-base/v2-inference.yaml"
)

original_torch_load = torch.load


def torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return original_torch_load(*args, **kwargs)


torch.load = torch_load_compat

try:
    ldm_ae = load_model_from_config(
        config,
        "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"
    )
finally:
    torch.load = original_torch_load

ldm_aef = ldm_ae.first_stage_model

ldm_aef.eval()
ldm_aef.to(device=device, dtype=torch.float32)

print("Loading pretrained Stable Signature decoder...")

state_dict = torch.load(
    "models/sd2_decoder.pth",
    map_location="cpu",
    weights_only=True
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

print("Missing decoder keys:", len(missing))
print("Unexpected decoder keys:", len(unexpected))

if missing or unexpected:
    raise RuntimeError(
        "Stable Signature decoder compatibility check failed."
    )


# ============================================================
# 3. LOAD DIFFUSERS PIPELINE
# ============================================================

print("\nLoading Diffusers pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    "manojb/stable-diffusion-2-1-base",
    torch_dtype=torch.float32
).to(device)


# ============================================================
# 4. APPLY FP16 + NATIVE SDPA
# ============================================================

print("\nApplying PyTorch 2.6 FP16 optimization...")

pipe.unet.to(dtype=torch.float16)
pipe.text_encoder.to(dtype=torch.float16)

pipe.vae.to(dtype=torch.float32)
ldm_aef.to(device=device, dtype=torch.float32)

# Preserve the original VAE decoder.
original_vae_decode = pipe.vae.decode


def vae_decode_fp32_channelslast(latents, *args, **kwargs):
    latents = latents.float().contiguous(
        memory_format=torch.channels_last
    )

    return original_vae_decode(
        latents, *args, **kwargs
    )


pipe.vae.decode = vae_decode_fp32_channelslast


# ============================================================
# 5. APPLY CHANNELS LAST MEMORY FORMAT
# ============================================================

print("\nApplying Channels Last memory format...")

# U-Net convolution weights.
pipe.unet.to(memory_format=torch.channels_last)

# VAE convolution weights.
pipe.vae.to(memory_format=torch.channels_last)


# Convert U-Net input activations to Channels Last.
def unet_channels_last_pre_hook(module, args, kwargs):

    if len(args) > 0:
        sample = args[0].contiguous(
            memory_format=torch.channels_last
        )

        args = (sample,) + args[1:]

    elif "sample" in kwargs:
        kwargs["sample"] = kwargs["sample"].contiguous(
            memory_format=torch.channels_last
        )

    return args, kwargs


unet_hook_handle = pipe.unet.register_forward_pre_hook(
    unet_channels_last_pre_hook,
    with_kwargs=True
)


# ============================================================
# 6. VERIFY CONFIGURATION
# ============================================================

processors = set(
    type(p).__name__
    for p in pipe.unet.attn_processors.values()
)

unet_conv = next(
    p for p in pipe.unet.parameters()
    if p.ndim == 4
)

vae_conv = next(
    p for p in pipe.vae.parameters()
    if p.ndim == 4
)

print("\n========== CONFIGURATION VERIFICATION ==========")

print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

print("Attention processors:", processors)

print("U-Net dtype:", next(pipe.unet.parameters()).dtype)
print("Text encoder dtype:", next(pipe.text_encoder.parameters()).dtype)
print("VAE dtype:", next(pipe.vae.parameters()).dtype)
print("Stable Signature decoder dtype:", next(ldm_aef.parameters()).dtype)

print(
    "U-Net Channels Last:",
    unet_conv.is_contiguous(
        memory_format=torch.channels_last
    )
)

print(
    "VAE Channels Last:",
    vae_conv.is_contiguous(
        memory_format=torch.channels_last
    )
)

if processors != {"AttnProcessor2_0"}:
    raise RuntimeError("Native SDPA is not active.")

if next(pipe.unet.parameters()).dtype != torch.float16:
    raise RuntimeError("U-Net is not FP16.")

if next(pipe.text_encoder.parameters()).dtype != torch.float16:
    raise RuntimeError("Text encoder is not FP16.")

if next(pipe.vae.parameters()).dtype != torch.float32:
    raise RuntimeError("VAE is not FP32.")

if next(ldm_aef.parameters()).dtype != torch.float32:
    raise RuntimeError("Stable Signature decoder is not FP32.")

if not unet_conv.is_contiguous(
    memory_format=torch.channels_last
):
    raise RuntimeError("U-Net Channels Last verification failed.")

if not vae_conv.is_contiguous(
    memory_format=torch.channels_last
):
    raise RuntimeError("VAE Channels Last verification failed.")

print("\nAll precision, SDPA and Channels Last checks passed.")


# ============================================================
# 7. GENERATION
# ============================================================

results = []

for i, (prompt, seed) in enumerate(zip(prompts, seeds)):

    filename = f"img_{i:02d}.png"

    print("\n" + "=" * 60)
    print(f"[{i + 1}/10] Generating {filename}")
    print("Prompt:", prompt)
    print("Seed:", seed)

    # --------------------------------------------------------
    # NON-WATERMARKED GENERATION
    # PRIMARY GENERATION BENCHMARK
    # --------------------------------------------------------

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    start = time.time()

    with torch.inference_mode():

        img_nw = pipe(
            prompt,
            num_inference_steps=steps,
            generator=generator
        ).images[0]

    torch.cuda.synchronize()

    nw_time = time.time() - start

    nw_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    nw_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 3)
    )

    img_nw.save(
        os.path.join(nw_dir, filename)
    )

    # --------------------------------------------------------
    # WATERMARKED GENERATION
    # No time or VRAM measurement here.
    # --------------------------------------------------------

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    pipe.vae.decode = (
        lambda x, *args, **kwargs:
        ldm_aef.decode(x.float()).unsqueeze(0)
    )

    try:

        with torch.inference_mode():

            img_w = pipe(
                prompt,
                num_inference_steps=steps,
                generator=generator
            ).images[0]

    finally:

        # Restore the FP32 Channels Last VAE wrapper.
        pipe.vae.decode = vae_decode_fp32_channelslast

    img_w.save(
        os.path.join(w_dir, filename)
    )

    # --------------------------------------------------------
    # COLLECT NW BENCHMARK RESULTS
    # --------------------------------------------------------

    results.append([
        filename,
        seed,
        nw_time,
        nw_allocated,
        nw_reserved
    ])

    print(f"NW generation time: {nw_time:.4f} s")
    print(f"NW peak allocated VRAM: {nw_allocated:.4f} GB")
    print(f"NW peak reserved VRAM: {nw_reserved:.4f} GB")

    print("Saved NW image:", filename)
    print("Saved W image:", filename)


# ============================================================
# 8. REMOVE HOOK
# ============================================================

unet_hook_handle.remove()


# ============================================================
# 9. SAVE INDIVIDUAL RESULTS
# ============================================================

results_path = os.path.join(
    output_dir,
    "torch26_fp16_channelslast_generation_results.csv"
)

with open(results_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image",
        "Seed",
        "NW_Generation_Time",
        "NW_Peak_Allocated_GB",
        "NW_Peak_Reserved_GB"
    ])

    writer.writerows(results)


# ============================================================
# 10. SAVE SUMMARY
# ============================================================

avg_generation_time = sum(
    r[2] for r in results
) / len(results)

max_allocated = max(
    r[3] for r in results
)

max_reserved = max(
    r[4] for r in results
)

summary_path = os.path.join(
    output_dir,
    "torch26_fp16_channelslast_generation_summary.csv"
)

with open(summary_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["Metric", "Value"])

    writer.writerow([
        "Average NW Generation Time (s/image)",
        avg_generation_time
    ])

    writer.writerow([
        "Maximum NW Peak Allocated VRAM (GB)",
        max_allocated
    ])

    writer.writerow([
        "Maximum NW Peak Reserved VRAM (GB)",
        max_reserved
    ])


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("PYTORCH 2.6 + SDPA + FP16 + CHANNELS LAST SUMMARY")
print("=" * 60)

print("Number of NW images:", len(results))
print("Number of W images:", len(results))

print(
    f"Average NW generation time: "
    f"{avg_generation_time:.4f} s/image"
)

print(
    f"Maximum NW peak allocated VRAM: "
    f"{max_allocated:.4f} GB"
)

print(
    f"Maximum NW peak reserved VRAM: "
    f"{max_reserved:.4f} GB"
)

print("\nResults saved:")
print(results_path)
print(summary_path)

print("\nNW images:", nw_dir)
print("W images:", w_dir)

print("\nAll 10 image pairs generated successfully.")
