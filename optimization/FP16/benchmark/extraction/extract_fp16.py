
import os
import csv
import time
import torch
from PIL import Image
from torchvision import transforms


# ==================================================
# 1. CONFIGURATION
# ==================================================

device = torch.device("cuda")

# FP16-generated watermarked images
image_dir = (
    "optimization/FP16/benchmark/generation/"
    "output_fp16/imgs_w"
)

# Separate FP16 extraction results
output_dir = (
    "optimization/FP16/benchmark/extraction/"
    "output_fp16"
)

os.makedirs(output_dir, exist_ok=True)

# Same original FP32 TorchScript decoder
decoder_path = "models/dec_48b_whit.torchscript.pt"

# Original 48-bit watermark key
key_str = "111010110101000001010111010011010100010000100111"

key = torch.tensor(
    [k == "1" for k in key_str],
    dtype=torch.bool,
    device=device
)

csv_path = os.path.join(
    output_dir,
    "fp16_extraction_results.csv"
)

summary_path = os.path.join(
    output_dir,
    "fp16_extraction_summary.csv"
)


# ==================================================
# 2. IMAGE PREPROCESSING
# Same as run_evals.py
# ==================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# 3. LOAD MESSAGE DECODER
# ==================================================

print("\nLoading FP32 decoder for FP16 image extraction...")

decoder = torch.jit.load(
    decoder_path
).to(device)

decoder.eval()

print("Decoder loaded successfully.")


# ==================================================
# 4. EXTRACTION FUNCTION
# ==================================================

@torch.inference_mode()
def extract_and_measure(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    start = time.perf_counter()

    decoded = decoder(image_tensor)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # Convert decoder output into binary message
    predicted_bits = decoded[0] > 0

    # Calculate bit accuracy
    bit_accuracy = (
        (predicted_bits == key)
        .float()
        .mean()
        .item()
    )

    # Convert extracted bits into a string
    extracted_message = "".join(
        "1" if bit else "0"
        for bit in predicted_bits.cpu().tolist()
    )

    # GPU memory measurements
    peak_allocated = (
        torch.cuda.max_memory_allocated(device)
        / (1024 ** 3)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(device)
        / (1024 ** 3)
    )

    return (
        elapsed,
        peak_allocated,
        peak_reserved,
        extracted_message,
        bit_accuracy
    )


# ==================================================
# 5. VERIFY INPUT IMAGES
# ==================================================

image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if len(image_files) != 10:
    raise RuntimeError(
        f"Expected 10 FP16 images, found {len(image_files)}"
    )

print("\nNumber of FP16 images:", len(image_files))


# ==================================================
# 6. WARM-UP
# ==================================================

print("\nRunning FP16 extraction warm-up...")

warmup_path = os.path.join(
    image_dir,
    image_files[0]
)

_ = extract_and_measure(warmup_path)

torch.cuda.synchronize()
torch.cuda.empty_cache()

print("Warm-up completed.")


# ==================================================
# 7. BENCHMARK EXTRACTION
# ==================================================

results = []

for i, filename in enumerate(image_files):

    image_path = os.path.join(
        image_dir,
        filename
    )

    print(
        f"\n[{i + 1}/10] Extracting {filename}"
    )

    (
        elapsed,
        allocated,
        reserved,
        extracted_message,
        bit_accuracy
    ) = extract_and_measure(image_path)

    print(
        "Extraction time:",
        round(elapsed, 6),
        "seconds"
    )

    print(
        "Peak allocated VRAM:",
        round(allocated, 4),
        "GB"
    )

    print(
        "Peak reserved VRAM:",
        round(reserved, 4),
        "GB"
    )

    print(
        "Extracted message:",
        extracted_message
    )

    print(
        "Bit accuracy:",
        round(bit_accuracy * 100, 2),
        "%"
    )

    results.append([
        filename,
        elapsed,
        allocated,
        reserved,
        extracted_message,
        bit_accuracy
    ])


# ==================================================
# 8. SAVE INDIVIDUAL RESULTS
# ==================================================

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "image_name",
        "extraction_time_sec",
        "peak_allocated_vram_gb",
        "peak_reserved_vram_gb",
        "extracted_message",
        "bit_accuracy"
    ])

    writer.writerows(results)


# ==================================================
# 9. CALCULATE SUMMARY
# ==================================================

avg_time = sum(
    row[1] for row in results
) / len(results)

max_allocated = max(
    row[2] for row in results
)

max_reserved = max(
    row[3] for row in results
)

avg_accuracy = sum(
    row[5] for row in results
) / len(results)


# ==================================================
# 10. SAVE SUMMARY
# ==================================================

with open(summary_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "average_extraction_time_sec",
        "maximum_peak_allocated_vram_gb",
        "maximum_peak_reserved_vram_gb",
        "average_bit_accuracy"
    ])

    writer.writerow([
        avg_time,
        max_allocated,
        max_reserved,
        avg_accuracy
    ])


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n======================================")

print("FP16 IMAGE EXTRACTION BENCHMARK COMPLETED")

print("======================================")

print(
    "Average extraction time:",
    round(avg_time, 6),
    "seconds/image"
)

print(
    "Maximum peak allocated VRAM:",
    round(max_allocated, 4),
    "GB"
)

print(
    "Maximum peak reserved VRAM:",
    round(max_reserved, 4),
    "GB"
)

print(
    "Average bit accuracy:",
    round(avg_accuracy * 100, 2),
    "%"
)

print("\nIndividual results:", csv_path)

print("Summary results:", summary_path)
