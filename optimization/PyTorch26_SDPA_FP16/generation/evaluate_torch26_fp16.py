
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

# PyTorch 2.6 + SDPA + FP16 watermarked images
image_dir = (
    "optimization/PyTorch26_SDPA_FP16/"
    "generation/output/imgs_w"
)

# Separate Optimization 2 quality results
output_dir = (
    "optimization/PyTorch26_SDPA_FP16/"
    "generation/output/quality_results"
)

os.makedirs(output_dir, exist_ok=True)

csv_path = os.path.join(
    output_dir,
    "torch26_fp16_img_metrics.csv"
)

summary_path = os.path.join(
    output_dir,
    "torch26_fp16_quality_summary.csv"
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
        f"Expected 10 Optimization 2 images, found {len(image_files)}"
    )

if reference_files != image_files:
    raise RuntimeError(
        "Reference and Optimization 2 image filenames do not match."
    )

print("Reference images:", len(reference_files))
print("Optimization 2 images:", len(image_files))

# ==================================================
# 3. CALCULATE IMAGE QUALITY METRICS
# Same formulas as run_evals.py and FP16 evaluation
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
            f"Image dimensions differ for {filename}: "
            f"{reference_image.shape} vs {optimized_image.shape}"
        )

    ssim = structural_similarity(
        reference_image,
        optimized_image,
        channel_axis=2
    )

    psnr = peak_signal_noise_ratio(
        reference_image,
        optimized_image
    )

    linf = np.amax(
        np.abs(
            reference_image.astype(int)
            - optimized_image.astype(int)
        )
    )

    print("PSNR:", round(psnr, 4))
    print("SSIM:", round(ssim, 4))
    print("Linf:", int(linf))

    results.append({
        "filename": filename,
        "ssim": ssim,
        "psnr": psnr,
        "linf": linf
    })

# ==================================================
# 4. SAVE INDIVIDUAL IMAGE RESULTS
# ==================================================

df = pd.DataFrame(results)

df.to_csv(
    csv_path,
    index=False
)

# ==================================================
# 5. CALCULATE SUMMARY STATISTICS
# ==================================================

ssims = df["ssim"].tolist()
psnrs = df["psnr"].tolist()
linfs = df["linf"].tolist()

summary = {
    "metric": ["SSIM", "PSNR", "Linf"],
    "mean": [
        np.mean(ssims),
        np.mean(psnrs),
        np.mean(linfs)
    ],
    "std": [
        np.std(ssims),
        np.std(psnrs),
        np.std(linfs)
    ],
    "minimum": [
        np.min(ssims),
        np.min(psnrs),
        np.min(linfs)
    ],
    "maximum": [
        np.max(ssims),
        np.max(psnrs),
        np.max(linfs)
    ]
}

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    summary_path,
    index=False
)

# ==================================================
# 6. PRINT FINAL RESULTS
# ==================================================

print("\n======================================")
print("PYTORCH 2.6 + SDPA + FP16 IMAGE QUALITY")
print("======================================")

print(
    f"SSIM: {np.mean(ssims):.4f} "
    f"+/- {np.std(ssims):.4f} "
    f"[{np.min(ssims):.4f}, {np.max(ssims):.4f}]"
)

print(
    f"PSNR: {np.mean(psnrs):.4f} "
    f"+/- {np.std(psnrs):.4f} "
    f"[{np.min(psnrs):.4f}, {np.max(psnrs):.4f}]"
)

print(
    f"Linf: {np.mean(linfs):.4f} "
    f"+/- {np.std(linfs):.4f} "
    f"[{np.min(linfs):.4f}, {np.max(linfs):.4f}]"
)

print("\nIndividual results:", csv_path)
print("Summary results:", summary_path)
