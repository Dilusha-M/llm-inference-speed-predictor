from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
GPU_SPECS_PATH = RAW_DATA_DIR / "gpu_specs_raw.csv"
BENCHMARK_PATH = RAW_DATA_DIR / "benchmark_raw.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "llm_gpu_tps_dataset.csv"

REQUIRED_GPU_SPEC_COLUMNS = [
    "gpu_name",
    "gpu_generation",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
]
REQUIRED_BENCHMARK_COLUMNS = [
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
OUTPUT_COLUMNS = [
    "gpu_name",
    "gpu_generation",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
    "model_family",
    "model_size_b",
    "is_moe",
    "active_parameters_b",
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


def load_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}. Create the file before running data preparation."
        )

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{description} is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"{description} could not be parsed as CSV: {path}") from exc


def require_columns(data: pd.DataFrame, required_columns: list[str], description: str) -> None:
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(
            f"{description} is missing required columns: {', '.join(missing_columns)}"
        )


def require_exact_schema(
    data: pd.DataFrame, expected_columns: list[str], description: str
) -> None:
    actual_columns = data.columns.tolist()
    if actual_columns != expected_columns:
        raise ValueError(
            f"{description} must use this exact column order: "
            + ", ".join(expected_columns)
            + ". Found: "
            + ", ".join(actual_columns)
        )


def placeholder_mask(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def prepare_dataset() -> pd.DataFrame:
    gpu_specs = load_csv(GPU_SPECS_PATH, "GPU specifications CSV")
    benchmarks = load_csv(BENCHMARK_PATH, "benchmark CSV")

    require_columns(gpu_specs, REQUIRED_GPU_SPEC_COLUMNS, "GPU specifications CSV")
    require_exact_schema(benchmarks, REQUIRED_BENCHMARK_COLUMNS, "Benchmark CSV")

    non_generation_mask = (
        benchmarks["measurement_type"].astype(str).str.strip().str.lower() != "generation"
    )
    placeholder_rows = int(placeholder_mask(benchmarks["is_placeholder"]).sum())
    non_generation_rows = int(non_generation_mask.sum())

    missing_specs = sorted(
        set(benchmarks["gpu_name"].dropna()) - set(gpu_specs["gpu_name"].dropna())
    )

    merged = benchmarks.merge(gpu_specs, on="gpu_name", how="left", validate="many_to_one")
    merged = merged[OUTPUT_COLUMNS]

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print(f"Raw benchmark shape: {benchmarks.shape}")
    print(f"GPU specs shape: {gpu_specs.shape}")
    print(f"Merged dataset shape: {merged.shape}")
    print("\nMissing values by column:")
    print(merged.isna().sum().to_string())

    if missing_specs:
        print("\nGPU names missing specifications:")
        for gpu_name in missing_specs:
            print(f"- {gpu_name}")
    else:
        print("\nGPU names missing specifications: none")

    print(f"\nPlaceholder row count: {placeholder_rows}")
    print(f"Non-generation row count: {non_generation_rows}")

    if placeholder_rows:
        print(
            "Warning: placeholder rows are examples only. Replace them with verified "
            "benchmark data before training."
        )

    if non_generation_rows:
        print(
            "Warning: non-generation rows are kept in the processed dataset, but training "
            "filters to measurement_type == 'generation'."
        )

    print(f"\nSaved processed dataset to: {OUTPUT_PATH}")
    return merged


if __name__ == "__main__":
    prepare_dataset()
