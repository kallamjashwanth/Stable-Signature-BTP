
import os
import csv
import time
import torch
import numpy as np

from torchvision import transforms
import utils


# ==================================================
# 1. CONFIGURATION
# ==================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

image_dir = (
    "optimization/PyTorch26_SDPA_FP16_Compile/"
    "generation/output/imgs_w"
)

output_dir = (
    "optimization/PyTorch26_SDPA_FP16_Compile/"
    "extraction/output"
)

os.makedirs(output_dir, exist_ok=True)

decoder_path = "models/dec_48b_whit.torchscript.pt"

key_str = "111010110101000001010111010011010100010000100111"

key = torch.tensor(
    [int(k) for k in key_str],
    dtype=torch.bool,
    device=device
)

csv_path = os.path.join(
    output_dir,
    "torch26_fp16_compile_extraction_results.csv"
)

summary_path = os.path.join(
    output_dir,
    "torch26_fp16_compile_extraction_summary.csv"
)


# ==================================================
# 2. ORIGINAL run_evals.py PREPROCESSING
# ==================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# 3. VERIFY INPUT IMAGES
# ==================================================

if not os.path.isdir(image_dir):
    raise FileNotFoundError(
        f"Image directory not found: {image_dir}"
    )

image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if len(image_files) != 10:
    raise RuntimeError(
        f"Expected 10 images, found {len(image_files)}"
    )

print("Optimization 4 images:", len(image_files))


# ==================================================
# 4. LOAD ORIGINAL TORCHSCRIPT DECODER
# ==================================================

print("\nLoading original FP32 TorchScript decoder...")

decoder = torch.jit.load(
    decoder_path,
    map_location=device
)

decoder.eval()

print("Decoder loaded successfully.")


# ==================================================
# 5. LOAD IMAGES USING ORIGINAL PROJECT DATALOADER
# ==================================================

# Batch size 1 allows per-image timing and memory measurements.
data_loader = utils.get_dataloader(
    image_dir,
    transform,
    batch_size=1,
    collate_fn=None
)

if len(data_loader.dataset) != len(image_files):
    raise RuntimeError(
        "Dataloader image count does not match image directory."
    )


# ==================================================
# 6. WARM-UP
# ==================================================

print("\nRunning extraction warm-up...")

first_batch = next(iter(data_loader)).to(device)

with torch.no_grad():
    _ = decoder(first_batch)

if device.type == "cuda":
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

print("Warm-up completed.")


# ==================================================
# 7. EXTRACTION BENCHMARK
# ==================================================

results = []

extraction_times = []
allocated_memory = []
reserved_memory = []
bit_accuracies = []

print("\nStarting extraction benchmark...\n")

for index, imgs in enumerate(data_loader):

    image_name = image_files[index]

    imgs = imgs.to(device)

    keys = key.unsqueeze(0).repeat(imgs.shape[0], 1)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        decoded = decoder(imgs)

        # Exact original run_evals.py decoding logic
        predicted_bits = decoded > 0

        diff = ~torch.logical_xor(
            predicted_bits,
            keys > 0
        )

        bit_accs = (
            torch.sum(diff, dim=-1) / diff.shape[-1]
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    extraction_time = end_time - start_time

    bit_accuracy = bit_accs.item() * 100.0

    correct_bits = int(
        torch.sum(diff).item()
    )

    if device.type == "cuda":

        peak_allocated = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved() / (1024 ** 3)
        )

    else:
        peak_allocated = 0.0
        peak_reserved = 0.0

    extraction_times.append(extraction_time)
    allocated_memory.append(peak_allocated)
    reserved_memory.append(peak_reserved)
    bit_accuracies.append(bit_accuracy)

    results.append({
        "Image": image_name,
        "Extraction_Time_s": extraction_time,
        "Peak_Allocated_VRAM_GB": peak_allocated,
        "Peak_Reserved_VRAM_GB": peak_reserved,
        "Correct_Bits": correct_bits,
        "Total_Bits": len(key),
        "Bit_Accuracy_Percent": bit_accuracy
    })

    print(
        f"[{index + 1}/{len(image_files)}] "
        f"{image_name} | "
        f"Time: {extraction_time:.6f} s | "
        f"Accuracy: {bit_accuracy:.2f}% | "
        f"Allocated: {peak_allocated:.4f} GB | "
        f"Reserved: {peak_reserved:.4f} GB"
    )


# ==================================================
# 8. SAVE INDIVIDUAL RESULTS
# ==================================================

fieldnames = [
    "Image",
    "Extraction_Time_s",
    "Peak_Allocated_VRAM_GB",
    "Peak_Reserved_VRAM_GB",
    "Correct_Bits",
    "Total_Bits",
    "Bit_Accuracy_Percent"
]

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ==================================================
# 9. CALCULATE SUMMARY
# ==================================================

summary = {
    "Number_of_Images": len(image_files),

    "Average_Extraction_Time_s": np.mean(
        extraction_times
    ),

    "Maximum_Peak_Allocated_VRAM_GB": max(
        allocated_memory
    ),

    "Maximum_Peak_Reserved_VRAM_GB": max(
        reserved_memory
    ),

    "Average_Bit_Accuracy_Percent": np.mean(
        bit_accuracies
    )
}


# ==================================================
# 10. SAVE SUMMARY
# ==================================================

with open(summary_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["Metric", "Value"])

    for metric, value in summary.items():
        writer.writerow([metric, value])


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 65)
print("PYTORCH 2.6 + SDPA + FP16 + TORCH.COMPILE EXTRACTION")
print("=" * 65)

print("Number of images:", len(image_files))

print(
    f"Average extraction time: "
    f"{summary['Average_Extraction_Time_s']:.6f} seconds/image"
)

print(
    f"Maximum peak allocated VRAM: "
    f"{summary['Maximum_Peak_Allocated_VRAM_GB']:.4f} GB"
)

print(
    f"Maximum peak reserved VRAM: "
    f"{summary['Maximum_Peak_Reserved_VRAM_GB']:.4f} GB"
)

print(
    f"Average bit accuracy: "
    f"{summary['Average_Bit_Accuracy_Percent']:.2f} %"
)

print("\nIndividual results:", csv_path)
print("Summary results:", summary_path)

print("=" * 65)
