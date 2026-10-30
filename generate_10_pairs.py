import os
import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config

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

base_dir = "evaluation10"
nw_dir = os.path.join(base_dir, "imgs_nw")
w_dir = os.path.join(base_dir, "imgs_w")

os.makedirs(nw_dir, exist_ok=True)
os.makedirs(w_dir, exist_ok=True)

print("Loading base SD2 model...")
config = OmegaConf.load(
    "sd/stable-diffusion-2-1-base/v2-inference.yaml"
)
ldm_ae = load_model_from_config(
    config,
    "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"
)
ldm_aef = ldm_ae.first_stage_model
ldm_aef.eval()

print("Loading pretrained Stable Signature decoder...")
state_dict = torch.load("models/sd2_decoder.pth", map_location="cpu")
incompatible = ldm_aef.load_state_dict(state_dict, strict=False)

missing = [k for k in incompatible.missing_keys
           if k.startswith("decoder.")]
unexpected = [k for k in incompatible.unexpected_keys
              if k.startswith("decoder.")]

print("Missing decoder keys:", len(missing))
print("Unexpected decoder keys:", len(unexpected))

if missing or unexpected:
    raise RuntimeError("Decoder compatibility check failed.")

print("Loading Diffusers pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    "sd2-community/stable-diffusion-2"
).to(device)
original_vae_decode = pipe.vae.decode

for i, (prompt, seed) in enumerate(zip(prompts, seeds)):
    filename = f"img_{i:02d}.png"
    nw_path = os.path.join(nw_dir, filename)
    w_path = os.path.join(w_dir, filename)

    if os.path.isfile(nw_path) and os.path.isfile(w_path):
        print(f"Already generated; skipping {filename}")
        continue
    print(f"\n[{i + 1}/10] Prompt: {prompt}")
    print(f"Seed: {seed}")

    # Generate non-watermarked image.
    generator = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        img_nw = pipe(
            prompt,
            num_inference_steps=steps,
            generator=generator
        ).images[0]

    img_nw.save(os.path.join(nw_dir, filename))

    # Generate watermarked image with the same initial seed.
    pipe.vae.decode = (
        lambda x, *args, **kwargs: ldm_aef.decode(x).unsqueeze(0)
    )

    generator = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        img_w = pipe(
            prompt,
            num_inference_steps=steps,
            generator=generator
        ).images[0]

    img_w.save(os.path.join(w_dir, filename))

    # Restore the original VAE decoder for the next pair.
    pipe.vae.decode = original_vae_decode

    print("Saved:", filename)

print("\nAll 10 pairs generated.")
print("Non-watermarked folder:", nw_dir)
print("Watermarked folder:", w_dir)
