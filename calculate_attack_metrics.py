
import os
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

import utils_img


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_DIR = "evaluation10/imgs_w"
OUTPUT_DIR = "evaluation10/attack_metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Convert normalized tensor to PIL image
# --------------------------------------------------

def tensor_to_pil(tensor):

    tensor = utils_img.unnormalize_img(tensor)
    tensor = torch.clamp(tensor, 0, 1)

    array = (
        tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy() * 255
    )

    array = np.clip(
        np.round(array), 0, 255
    ).astype(np.uint8)

    return Image.fromarray(array, mode="RGB")


# --------------------------------------------------
# Calculate PSNR and SSIM
# --------------------------------------------------

def calculate_metrics(reference, attacked):

    reference = reference.convert("RGB")
    attacked = attacked.convert("RGB")

    # Full-frame comparison:
    # Align attacked image dimensions to reference
    # using bicubic interpolation when necessary.

    if attacked.size != reference.size:
        attacked = attacked.resize(
            reference.size,
            Image.Resampling.BICUBIC
        )

    ref = np.asarray(reference, dtype=np.uint8)
    test = np.asarray(attacked, dtype=np.uint8)

    psnr = peak_signal_noise_ratio(
        ref, test, data_range=255
    )

    ssim = structural_similarity(
        ref,
        test,
        channel_axis=2,
        data_range=255
    )

    return float(psnr), float(ssim)


# --------------------------------------------------
# Official Stable Signature attack definitions
# --------------------------------------------------

attacks = {

    "none": lambda x: x,

    "crop_05": lambda x: utils_img.center_crop(x, 0.5),
    "crop_01": lambda x: utils_img.center_crop(x, 0.1),

    "rot_25": lambda x: utils_img.rotate(x, 25),
    "rot_90": lambda x: utils_img.rotate(x, 90),

    "jpeg_80": lambda x: utils_img.jpeg_compress(x, 80),
    "jpeg_50": lambda x: utils_img.jpeg_compress(x, 50),

    "brightness_1p5": lambda x: utils_img.adjust_brightness(x, 1.5),
    "brightness_2": lambda x: utils_img.adjust_brightness(x, 2),

    "contrast_1p5": lambda x: utils_img.adjust_contrast(x, 1.5),
    "contrast_2": lambda x: utils_img.adjust_contrast(x, 2),

    "saturation_1p5": lambda x: utils_img.adjust_saturation(x, 1.5),
    "saturation_2": lambda x: utils_img.adjust_saturation(x, 2),

    "sharpness_1p5": lambda x: utils_img.adjust_sharpness(x, 1.5),
    "sharpness_2": lambda x: utils_img.adjust_sharpness(x, 2),

    "resize_05": lambda x: utils_img.resize(x, 0.5),
    "resize_01": lambda x: utils_img.resize(x, 0.1),

    "overlay_text": lambda x: utils_img.overlay_text(
        x,
        [76, 111, 114, 101, 109, 32, 73, 112, 115, 117, 109]
    ),

    "comb": lambda x: utils_img.jpeg_compress(
        utils_img.adjust_brightness(
            utils_img.center_crop(x, 0.5),
            1.5
        ),
        80
    )
}


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():

    filenames = sorted(
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg", ".webp")
        )
    )

    if not filenames:
        raise RuntimeError("No images found.")

    print("Device:", device)
    print("Number of images:", len(filenames))

    per_image_results = []
    summary_results = []

    for attack_name, attack_function in attacks.items():

        print("\nEvaluating:", attack_name)

        psnr_values = []
        ssim_values = []

        for filename in filenames:

            image_path = os.path.join(
                IMAGE_DIR, filename
            )

            with Image.open(image_path) as im:
                original = im.convert("RGB").copy()

            if attack_name == "none":

                attacked = original.copy()

            else:

                tensor = transform(
                    original
                ).unsqueeze(0).to(device)

                with torch.no_grad():
                    attacked_tensor = attack_function(tensor)

                attacked = tensor_to_pil(
                    attacked_tensor[0]
                )

            psnr, ssim = calculate_metrics(
                original, attacked
            )

            psnr_values.append(psnr)
            ssim_values.append(ssim)

            per_image_results.append({
                "filename": filename,
                "attack": attack_name,
                "PSNR": psnr,
                "SSIM": ssim
            })

        summary_results.append({

            "attack": attack_name,

            "num_images": len(filenames),

            "PSNR_mean": float(np.mean(psnr_values)),

            "PSNR_std": (
                float(np.std(psnr_values))
                if np.all(np.isfinite(psnr_values))
                else np.nan
            ),

            "SSIM_mean": float(np.mean(ssim_values)),

            "SSIM_std": float(np.std(ssim_values))

        })

    # Save per-image results

    per_image_df = pd.DataFrame(per_image_results)

    per_image_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "attack_metrics_per_image.csv"
        ),
        index=False
    )

    # Save summary results

    summary_df = pd.DataFrame(summary_results)

    summary_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "attack_metrics_summary.csv"
        ),
        index=False
    )

    print("\n" + "=" * 75)
    print("TABLE 3: IMAGE QUALITY UNDER ATTACKS")
    print("=" * 75)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
