
import os
import numpy as np
import pandas as pd

from PIL import Image
from skimage.metrics import (
    structural_similarity,
    peak_signal_noise_ratio
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

# Original FP32 non-watermarked reference images
reference_dir = "evaluation10/imgs_nw"

# Optimization 4 watermarked images
image_dir = (
    "optimization/PyTorch26_SDPA_FP16_Compile/"
    "generation/output/imgs_w"
)

# Separate Optimization 4 quality results
output_dir = (
    "optimization/PyTorch26_SDPA_FP16_Compile/"
    "generation/output/quality_results"
)

os.makedirs(output_dir, exist_ok=True)

csv_path = os.path.join(
    output_dir,
    "torch26_fp16_compile_img_metrics.csv"
)

summary_path = os.path.join(
    output_dir,
    "torch26_fp16_compile_quality_summary.csv"
)


# ==================================================
# 2. VERIFY INPUT IMAGES
# ==================================================

reference_files = sorted([
    f for f in os.listdir(reference_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if len(reference_files) != 10:
    raise RuntimeError(
        f"Expected 10 reference images, found {len(reference_files)}"
    )

if len(image_files) != 10:
    raise RuntimeError(
        f"Expected 10 Optimization 4 images, found {len(image_files)}"
    )

if reference_files != image_files:
    raise RuntimeError(
        "Reference and Optimization 4 image filenames do not match."
    )

print("Reference images:", len(reference_files))
print("Optimization 4 images:", len(image_files))


# ==================================================
# 3. CALCULATE IMAGE QUALITY METRICS
# Same metrics and formulas as previous evaluations
# ==================================================

results = []

for i, filename in enumerate(reference_files):

    print(f"\n[{i + 1}/10] Evaluating {filename}")

    reference_path = os.path.join(
        reference_dir,
        filename
    )

    image_path = os.path.join(
        image_dir,
        filename
    )

    reference_image = np.asarray(
        Image.open(reference_path).convert("RGB")
    )

    optimized_image = np.asarray(
        Image.open(image_path).convert("RGB")
    )

    if reference_image.shape != optimized_image.shape:
        raise RuntimeError(
            f"Image dimensions do not match for {filename}: "
            f"{reference_image.shape} vs {optimized_image.shape}"
        )

    # SSIM
    ssim_value = structural_similarity(
        reference_image,
        optimized_image,
        channel_axis=2,
        data_range=255
    )

    # PSNR
    psnr_value = peak_signal_noise_ratio(
        reference_image,
        optimized_image,
        data_range=255
    )

    # L-infinity distance
    linf_value = np.max(
        np.abs(
            reference_image.astype(np.int16)
            - optimized_image.astype(np.int16)
        )
    )

    results.append({
        "Image": filename,
        "SSIM": ssim_value,
        "PSNR": psnr_value,
        "L_inf": linf_value
    })

    print(
        f"SSIM: {ssim_value:.4f} | "
        f"PSNR: {psnr_value:.4f} | "
        f"L_inf: {linf_value}"
    )


# ==================================================
# 4. SAVE INDIVIDUAL IMAGE METRICS
# ==================================================

df = pd.DataFrame(results)

df.to_csv(csv_path, index=False)


# ==================================================
# 5. CALCULATE SUMMARY STATISTICS
# ==================================================

summary = {
    "Metric": ["SSIM", "PSNR", "L_inf"],

    "Mean": [
        df["SSIM"].mean(),
        df["PSNR"].mean(),
        df["L_inf"].mean()
    ],

    "Standard_Deviation": [
        df["SSIM"].std(),
        df["PSNR"].std(),
        df["L_inf"].std()
    ],

    "Minimum": [
        df["SSIM"].min(),
        df["PSNR"].min(),
        df["L_inf"].min()
    ],

    "Maximum": [
        df["SSIM"].max(),
        df["PSNR"].max(),
        df["L_inf"].max()
    ]
}

summary_df = pd.DataFrame(summary)

summary_df.to_csv(summary_path, index=False)


# ==================================================
# 6. DISPLAY FINAL RESULTS
# ==================================================

print("\n" + "=" * 60)
print("PYTORCH 2.6 + SDPA + FP16 + TORCH.COMPILE")
print("IMAGE QUALITY EVALUATION")
print("=" * 60)

for _, row in summary_df.iterrows():

    print(
        f"{row['Metric']}: "
        f"{row['Mean']:.4f} ± {row['Standard_Deviation']:.4f} "
        f"[{row['Minimum']:.4f}, {row['Maximum']:.4f}]"
    )

print("\nIndividual results:", csv_path)
print("Summary results:", summary_path)

print("=" * 60)
