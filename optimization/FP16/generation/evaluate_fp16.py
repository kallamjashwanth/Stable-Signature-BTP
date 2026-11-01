
import os
import csv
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

# FP16-generated watermarked images
fp16_image_dir = (
    "optimization/FP16/benchmark/generation/"
    "output_fp16/imgs_w"
)

# Separate FP16 quality results
output_dir = (
    "optimization/FP16/benchmark/generation/"
    "output_fp16/quality_results"
)

os.makedirs(output_dir, exist_ok=True)

csv_path = os.path.join(
    output_dir,
    "fp16_img_metrics.csv"
)

summary_path = os.path.join(
    output_dir,
    "fp16_quality_summary.csv"
)


# ==================================================
# 2. VERIFY INPUT IMAGES
# ==================================================

reference_files = sorted([
    f for f in os.listdir(reference_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

fp16_files = sorted([
    f for f in os.listdir(fp16_image_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if len(reference_files) != 10:
    raise RuntimeError(
        f"Expected 10 reference images, found {len(reference_files)}"
    )

if len(fp16_files) != 10:
    raise RuntimeError(
        f"Expected 10 FP16 images, found {len(fp16_files)}"
    )

if reference_files != fp16_files:
    raise RuntimeError(
        "Reference and FP16 image filenames do not match."
    )

print("Reference images:", len(reference_files))
print("FP16 images:", len(fp16_files))


# ==================================================
# 3. CALCULATE IMAGE QUALITY METRICS
# Same formulas as run_evals.py
# ==================================================

results = []

for i, filename in enumerate(reference_files):

    print(f"\n[{i + 1}/10] Evaluating {filename}")

    reference_path = os.path.join(
        reference_dir,
        filename
    )

    fp16_path = os.path.join(
        fp16_image_dir,
        filename
    )

    reference_image = np.asarray(
        Image.open(reference_path).convert("RGB")
    )

    fp16_image = np.asarray(
        Image.open(fp16_path).convert("RGB")
    )

    if reference_image.shape != fp16_image.shape:
        raise RuntimeError(
            f"Image dimensions differ for {filename}: "
            f"{reference_image.shape} vs {fp16_image.shape}"
        )

    # Original evaluation formulas
    ssim = structural_similarity(
        reference_image,
        fp16_image,
        channel_axis=2
    )

    psnr = peak_signal_noise_ratio(
        reference_image,
        fp16_image
    )

    linf = np.amax(
        np.abs(
            reference_image.astype(int)
            - fp16_image.astype(int)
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
print("FP16 IMAGE QUALITY EVALUATION COMPLETED")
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
