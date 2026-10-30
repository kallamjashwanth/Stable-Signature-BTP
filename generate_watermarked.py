import torch
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline
from utils_model import load_model_from_config

device = torch.device("cuda")

ldm_config = "sd/stable-diffusion-2-1-base/v2-inference.yaml"
ldm_ckpt = "sd/stable-diffusion-2-1-base/v2-1_512-ema-pruned.ckpt"

print(f">>> Building LDM model with config {ldm_config} and weights from {ldm_ckpt}...")
config = OmegaConf.load(ldm_config)
ldm_ae = load_model_from_config(config, ldm_ckpt)
ldm_aef = ldm_ae.first_stage_model
ldm_aef.eval()

print(">>> Loading pretrained Stable Signature decoder...")
state_dict = torch.load("models/sd2_decoder.pth", map_location="cpu")
incompatible = ldm_aef.load_state_dict(state_dict, strict=False)

unexpected_decoder_keys = [
    key for key in incompatible.unexpected_keys
    if key.startswith("decoder.")
]
missing_decoder_keys = [
    key for key in incompatible.missing_keys
    if key.startswith("decoder.")
]

print("Missing decoder keys:", len(missing_decoder_keys))
print("Unexpected decoder keys:", len(unexpected_decoder_keys))

if missing_decoder_keys or unexpected_decoder_keys:
    raise RuntimeError("Decoder verification failed. Image generation stopped.")

print(">>> Loading Diffusers pipeline...")
model = "sd2-community/stable-diffusion-2"
pipe = StableDiffusionPipeline.from_pretrained(model).to(device)

# Follow the official Stable Signature README.
pipe.vae.decode = (
    lambda x, *args, **kwargs: ldm_aef.decode(x).unsqueeze(0)
)

prompt = "the cat drinks water."
print(">>> Generating image for prompt:", prompt)

with torch.inference_mode():
    img = pipe(prompt, num_inference_steps=30).images[0]

output_path = "cat.png"
img.save(output_path)

print("SUCCESS: Watermarked image saved to", output_path)
