
import os
import csv
import time
import torch
from PIL import Image
from torchvision import transforms
from scipy.stats import binomtest

REPO = "/content/Stable-Signature-BTP"
os.chdir(REPO)

device = torch.device("cuda")
assert torch.cuda.is_available(), "CUDA GPU is required."

decoder_path = "models/dec_48b_whit.torchscript.pt"

key_str = "111010110101000001010111010011010100010000100111"
key = torch.tensor(
    [c == "1" for c in key_str],
    dtype=torch.bool,
    device=device
)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("Loading original FP32 watermark decoder...")
decoder = torch.jit.load(
    decoder_path, map_location=device
).eval()
print("Decoder loaded successfully.")

experiments = {
    "baseline": (
        "colab_experiments/baseline/N10/imgs_w",
        "colab_experiments/baseline/N10"
    ),
    "optimized": (
        "colab_experiments/optimized/N10/imgs_w",
        "colab_experiments/optimized/N10"
    )
}

@torch.inference_mode()
def extract(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    torch.cuda.synchronize()
    start = time.perf_counter()

    decoded = decoder(tensor)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    predicted = decoded[0] > 0
    correct = int((predicted == key).sum().item())
    accuracy = correct / len(key)

    message = "".join(
        "1" if bit else "0"
        for bit in predicted.cpu().tolist()
    )

    allocated = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
    )
    reserved = (
        torch.cuda.max_memory_reserved(device) / (1024**3)
    )

    p_value = binomtest(
        correct, len(key), 0.5, alternative="greater"
    ).pvalue

    return elapsed, allocated, reserved, message, correct, accuracy, p_value

for label, (image_dir, output_dir) in experiments.items():

    print("\n" + "=" * 65)
    print(f"{label.upper()} WATERMARK EXTRACTION")
    print("=" * 65)

    if not os.path.isdir(image_dir):
        raise FileNotFoundError(image_dir)

    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    if len(image_files) != 10:
        raise RuntimeError(
            f"{label}: expected 10 images, found {len(image_files)}"
        )

    print("Images found:", len(image_files))

    # Warm-up: excluded from benchmark
    warmup = os.path.join(image_dir, image_files[0])
    _ = extract(warmup)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("Warm-up completed.")

    results = []

    for i, filename in enumerate(image_files):
        image_path = os.path.join(image_dir, filename)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        elapsed, allocated, reserved, message, correct, accuracy, p_value = extract(
            image_path
        )

        results.append([
            filename,
            elapsed,
            allocated,
            reserved,
            message,
            correct,
            len(key),
            accuracy,
            p_value
        ])

        print(
            f"[{i+1}/10] {filename} | "
            f"Time: {elapsed:.6f}s | "
            f"Accuracy: {accuracy*100:.2f}% "
            f"({correct}/48)"
        )

    results_path = os.path.join(
        output_dir, f"{label}_extraction_results.csv"
    )
    summary_path = os.path.join(
        output_dir, f"{label}_extraction_summary.csv"
    )

    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_name",
            "extraction_time_sec",
            "peak_allocated_vram_gb",
            "peak_reserved_vram_gb",
            "extracted_message",
            "correct_bits",
            "total_bits",
            "bit_accuracy",
            "p_value"
        ])
        writer.writerows(results)

    avg_time = sum(r[1] for r in results) / len(results)
    max_allocated = max(r[2] for r in results)
    max_reserved = max(r[3] for r in results)
    avg_accuracy = sum(r[7] for r in results) / len(results)

    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerows([
            ["Number_of_Images", len(results)],
            ["Average_Extraction_Time_s", avg_time],
            ["Maximum_Peak_Allocated_VRAM_GB", max_allocated],
            ["Maximum_Peak_Reserved_VRAM_GB", max_reserved],
            ["Average_Bit_Accuracy_Percent", avg_accuracy * 100]
        ])

    print("\nSUMMARY:", label.upper())
    print(f"Average extraction time: {avg_time:.6f} s/image")
    print(f"Maximum allocated VRAM: {max_allocated:.4f} GB")
    print(f"Maximum reserved VRAM: {max_reserved:.4f} GB")
    print(f"Average bit accuracy: {avg_accuracy*100:.2f}%")
    print("Results:", results_path)
    print("Summary:", summary_path)

print("\nBOTH EXTRACTION BENCHMARKS COMPLETED.")
