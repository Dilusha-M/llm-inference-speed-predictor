from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
BENCHMARK_PATH = RAW_DATA_DIR / "benchmark_raw.csv"
PLACEHOLDER_EXAMPLES_PATH = RAW_DATA_DIR / "benchmark_placeholder_examples.csv"

SOURCE = "XiongjieDai/GPU-Benchmarks-on-LLM-Inference"
TG_CONTEXTS = [512, 1024, 4096, 8192]
BENCHMARK_COLUMNS = [
    "gpu_name",
    "model_family",
    "model_size_b",
    "active_parameters_b",
    "is_moe",
    "quantization",
    "backend",
    "context_length",
    "prompt_tokens",
    "generated_tokens",
    "tokens_per_second",
    "measurement_type",
    "cuda_runtime_version",
    "nvidia_driver_version",
    "backend_version",
    "os_name",
    "source",
    "is_placeholder",
]

GPU_NAME_MAP = {
    "3070 8GB": "RTX 3070",
    "3080 10GB": "RTX 3080",
    "3080 Ti 12GB": "RTX 3080 Ti",
    "4070 Ti 12GB": "RTX 4070 Ti",
    "4080 16GB": "RTX 4080",
    "3090 24GB": "RTX 3090",
    "4090 24GB": "RTX 4090",
    "RTX 4000 Ada 20GB": "RTX 4000 Ada",
    "RTX 5000 Ada 32GB": "RTX 5000 Ada",
    "RTX A6000 48GB": "RTX A6000",
    "RTX 6000 Ada 48GB": "RTX 6000 Ada",
    "A40 48GB": "A40",
    "L40S 48GB": "L40S",
    "A100 PCIe 80GB": "A100 PCIe",
    "A100 SXM 80GB": "A100 SXM",
    "H100 PCIe 80GB": "H100 PCIe",
}

# LLaMA 3 NVIDIA Gaming GPUs and NVIDIA Professional GPUs table from:
# https://github.com/XiongjieDai/GPU-Benchmarks-on-LLM-Inference
# Columns captured here are only tg 512, tg 1024, tg 4096, and tg 8192.
LLAMA3_NVIDIA_BENCHMARKS = [
    {"gpu": "3070 8GB", "model": "8B", "quantization": "Q4_K_M", "tg": [72.79, 70.94, 67.01, 61.64]},
    {"gpu": "3080 10GB", "model": "8B", "quantization": "Q4_K_M", "tg": [109.57, 106.40, 98.67, 89.90]},
    {"gpu": "3080 Ti 12GB", "model": "8B", "quantization": "Q4_K_M", "tg": [110.60, 106.71, 98.34, 88.63]},
    {"gpu": "4070 Ti 12GB", "model": "8B", "quantization": "Q4_K_M", "tg": [83.50, 82.21, 78.59, 73.46]},
    {"gpu": "4080 16GB", "model": "8B", "quantization": "Q4_K_M", "tg": [108.15, 106.22, 100.44, 93.71]},
    {"gpu": "4080 16GB", "model": "8B", "quantization": "F16", "tg": [40.58, 40.29, 39.44, "OOM"]},
    {"gpu": "3090 24GB", "model": "8B", "quantization": "Q4_K_M", "tg": [115.42, 111.74, 97.31, 87.49]},
    {"gpu": "3090 24GB", "model": "8B", "quantization": "F16", "tg": [47.40, 46.51, 44.79, 42.62]},
    {"gpu": "4090 24GB", "model": "8B", "quantization": "Q4_K_M", "tg": [130.58, 127.74, 119.44, 110.66]},
    {"gpu": "4090 24GB", "model": "8B", "quantization": "F16", "tg": [54.84, 54.34, 52.63, 50.88]},
    {"gpu": "RTX 4000 Ada 20GB", "model": "8B", "quantization": "Q4_K_M", "tg": [59.15, 58.59, 55.94, 52.39]},
    {"gpu": "RTX 4000 Ada 20GB", "model": "8B", "quantization": "F16", "tg": [20.92, 20.85, 20.50, 20.01]},
    {"gpu": "RTX 5000 Ada 32GB", "model": "8B", "quantization": "Q4_K_M", "tg": [91.39, 89.87, 85.01, 80.00]},
    {"gpu": "RTX 5000 Ada 32GB", "model": "8B", "quantization": "F16", "tg": [32.84, 32.67, 32.04, 31.27]},
    {"gpu": "RTX A6000 48GB", "model": "8B", "quantization": "Q4_K_M", "tg": [105.39, 102.22, 94.82, 86.73]},
    {"gpu": "RTX A6000 48GB", "model": "8B", "quantization": "F16", "tg": [40.71, 40.25, 39.14, 37.73]},
    {"gpu": "RTX A6000 48GB", "model": "70B", "quantization": "Q4_K_M", "tg": [14.71, 14.58, 14.09, 13.42]},
    {"gpu": "RTX 6000 Ada 48GB", "model": "8B", "quantization": "Q4_K_M", "tg": [133.44, 130.99, 120.74, 111.57]},
    {"gpu": "RTX 6000 Ada 48GB", "model": "8B", "quantization": "F16", "tg": [52.32, 51.97, 50.21, 48.79]},
    {"gpu": "RTX 6000 Ada 48GB", "model": "70B", "quantization": "Q4_K_M", "tg": [18.52, 18.36, 17.80, 16.97]},
    {"gpu": "A40 48GB", "model": "8B", "quantization": "Q4_K_M", "tg": [91.27, 88.95, 83.10, 76.45]},
    {"gpu": "A40 48GB", "model": "8B", "quantization": "F16", "tg": [34.26, 33.95, 33.06, 31.93]},
    {"gpu": "A40 48GB", "model": "70B", "quantization": "Q4_K_M", "tg": [11.60, 12.08, 11.68, 11.26]},
    {"gpu": "L40S 48GB", "model": "8B", "quantization": "Q4_K_M", "tg": [115.55, 113.60, 105.50, 97.98]},
    {"gpu": "L40S 48GB", "model": "8B", "quantization": "F16", "tg": [43.69, 43.42, 42.22, 41.05]},
    {"gpu": "L40S 48GB", "model": "70B", "quantization": "Q4_K_M", "tg": [15.46, 15.31, 14.92, 14.45]},
    {"gpu": "A100 PCIe 80GB", "model": "8B", "quantization": "Q4_K_M", "tg": [140.62, 138.31, 127.22, 117.60]},
    {"gpu": "A100 PCIe 80GB", "model": "8B", "quantization": "F16", "tg": [54.84, 54.56, 53.02, 51.24]},
    {"gpu": "A100 PCIe 80GB", "model": "70B", "quantization": "Q4_K_M", "tg": [22.31, 22.11, 20.93, 19.53]},
    {"gpu": "A100 SXM 80GB", "model": "8B", "quantization": "Q4_K_M", "tg": [135.04, 133.38, 125.09, 115.92]},
    {"gpu": "A100 SXM 80GB", "model": "8B", "quantization": "F16", "tg": [53.49, 53.18, 52.03, 50.52]},
    {"gpu": "A100 SXM 80GB", "model": "70B", "quantization": "Q4_K_M", "tg": [24.61, 24.33, 22.91, 21.32]},
    {"gpu": "H100 PCIe 80GB", "model": "8B", "quantization": "Q4_K_M", "tg": [145.55, 144.49, 136.06, 126.83]},
    {"gpu": "H100 PCIe 80GB", "model": "8B", "quantization": "F16", "tg": [68.03, 67.79, 65.97, 63.55]},
    {"gpu": "H100 PCIe 80GB", "model": "70B", "quantization": "Q4_K_M", "tg": [25.03, 25.01, 23.82, 22.39]},
]

PLACEHOLDER_EXAMPLES = [
    {
        "gpu_name": "RTX 3060",
        "model_family": "LLaMA",
        "model_size_b": 8,
        "active_parameters_b": 8,
        "is_moe": "no",
        "quantization": "Q4",
        "backend": "llama.cpp CUDA",
        "context_length": 4096,
        "prompt_tokens": 512,
        "generated_tokens": 256,
        "tokens_per_second": 45.2,
        "measurement_type": "generation",
        "cuda_runtime_version": "",
        "nvidia_driver_version": "",
        "backend_version": "",
        "os_name": "",
        "source": "placeholder",
        "is_placeholder": "true",
    },
]


def model_size_b(model: str) -> int:
    return int(model.removesuffix("B"))


def normalize_gpu_name(raw_name: str) -> str:
    if " * " in raw_name:
        raise ValueError(f"Multi-GPU rows are intentionally skipped: {raw_name}")
    return GPU_NAME_MAP[raw_name]


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for benchmark in LLAMA3_NVIDIA_BENCHMARKS:
        gpu_name = normalize_gpu_name(str(benchmark["gpu"]))
        size_b = model_size_b(str(benchmark["model"]))

        for context_length, tokens_per_second in zip(
            TG_CONTEXTS, benchmark["tg"], strict=True
        ):
            if str(tokens_per_second).strip().upper() == "OOM":
                continue

            rows.append(
                {
                    "gpu_name": gpu_name,
                    "model_family": "LLaMA",
                    "model_size_b": size_b,
                    "active_parameters_b": size_b,
                    "is_moe": "no",
                    "quantization": benchmark["quantization"],
                    "backend": "llama.cpp CUDA",
                    "context_length": context_length,
                    "prompt_tokens": context_length,
                    "generated_tokens": context_length,
                    "tokens_per_second": tokens_per_second,
                    "measurement_type": "generation",
                    "cuda_runtime_version": "12.1.1",
                    "nvidia_driver_version": "unknown",
                    "backend_version": "unknown",
                    "os_name": "Ubuntu 22.04.2",
                    "source": SOURCE,
                    "is_placeholder": "false",
                }
            )

    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=BENCHMARK_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, object]]) -> None:
    tokens_per_second = [float(row["tokens_per_second"]) for row in rows]

    print(f"Rows created: {len(rows)}")
    print("Unique GPU names:")
    for gpu_name in sorted({str(row["gpu_name"]) for row in rows}):
        print(f"- {gpu_name}")
    print(f"Unique model sizes: {sorted({row['model_size_b'] for row in rows})}")
    print(f"Unique quantizations: {sorted({row['quantization'] for row in rows})}")
    print(
        "Min/max tokens_per_second: "
        f"{min(tokens_per_second):.2f} / {max(tokens_per_second):.2f}"
    )


def main() -> None:
    rows = build_rows()
    write_csv(BENCHMARK_PATH, rows)
    write_csv(PLACEHOLDER_EXAMPLES_PATH, PLACEHOLDER_EXAMPLES)
    print(f"Saved benchmark data to: {BENCHMARK_PATH}")
    print(f"Saved placeholder examples to: {PLACEHOLDER_EXAMPLES_PATH}")
    print_summary(rows)


if __name__ == "__main__":
    main()
