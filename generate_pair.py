import os
import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config

device = torch.device("cuda")
prompt = "the cat drinks water."
seed = 42
steps = 30

ldm_config = "sd/stable-diffusion-2-1-base/v2-inference.yaml"
ldm_ckpt = "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"

# Load the base LDM model and pretrained watermarked decoder.
print("Loading base LDM model...")
config = OmegaConf.load(ldm_config)
ldm_ae = load_model_from_config(config, ldm_ckpt)
ldm_aef = ldm_ae.first_stage_model
ldm_aef.eval()

print("Loading Stable Signature decoder...")
state_dict = torch.load("models/sd2_decoder.pth", map_location="cpu")
incompatible = ldm_aef.load_state_dict(state_dict, strict=False)

if any(k.startswith("decoder.") for k in incompatible.missing_keys):
    raise RuntimeError("Missing decoder weights.")
if any(k.startswith("decoder.") for k in incompatible.unexpected_keys):
    raise RuntimeError("Unexpected decoder weights.")

# Load the accessible SD2 pipeline.
print("Loading Diffusers pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    "sd2-community/stable-diffusion-2"
).to(device)

# Create output folders.
nw_dir = "evaluation/imgs_nw"
w_dir = "evaluation/imgs_w"
os.makedirs(nw_dir, exist_ok=True)
os.makedirs(w_dir, exist_ok=True)

# Generate the non-watermarked image using the original pipeline VAE.
print("Generating non-watermarked image...")
generator = torch.Generator(device=device).manual_seed(seed)

with torch.inference_mode():
    img_nw = pipe(
        prompt,
        num_inference_steps=steps,
        generator=generator
    ).images[0]

img_nw.save(os.path.join(nw_dir, "cat.png"))

# Replace the VAE decoder with the pretrained Stable Signature decoder.
pipe.vae.decode = (
    lambda x, *args, **kwargs: ldm_aef.decode(x).unsqueeze(0)
)

# Reset the seed so the same initial random noise is used.
print("Generating watermarked image...")
generator = torch.Generator(device=device).manual_seed(seed)

with torch.inference_mode():
    img_w = pipe(
        prompt,
        num_inference_steps=steps,
        generator=generator
    ).images[0]

img_w.save(os.path.join(w_dir, "cat.png"))

print("\nPair generation complete.")
print("Non-watermarked:", os.path.join(nw_dir, "cat.png"))
print("Watermarked:", os.path.join(w_dir, "cat.png"))
print("Prompt:", prompt)
print("Seed:", seed)
print("Inference steps:", steps)
print("Image sizes:", img_nw.size, img_w.size)
