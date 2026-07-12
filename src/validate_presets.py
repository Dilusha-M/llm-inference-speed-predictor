from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = PROJECT_ROOT / "data" / "presets"
GPU_CATALOG_PATH = PRESETS_DIR / "gpu_catalog.csv"
MODEL_PRESETS_PATH = PRESETS_DIR / "model_presets.csv"

GPU_REQUIRED_COLUMNS = [
    "gpu_name",
    "gpu_generation",
    "gpu_segment",
    "is_laptop",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
    "notes",
]
MODEL_REQUIRED_COLUMNS = [
    "preset_name",
    "model_family",
    "model_size_b",
    "active_parameters_b",
    "is_moe",
    "quantization",
    "backend",
    "workload",
    "notes",
]
GPU_NUMERIC_COLUMNS = [
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
]
MODEL_NUMERIC_COLUMNS = ["model_size_b", "active_parameters_b"]
GPU_CRITICAL_COLUMNS = [column for column in GPU_REQUIRED_COLUMNS if column != "notes"]
MODEL_CRITICAL_COLUMNS = [
    column for column in MODEL_REQUIRED_COLUMNS if column != "notes"
]


def load_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return pd.read_csv(path)


def require_columns(
    data: pd.DataFrame,
    required_columns: list[str],
    description: str,
) -> None:
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            f"{description} is missing required columns: "
            + ", ".join(missing_columns)
        )


def require_numeric(
    data: pd.DataFrame,
    numeric_columns: list[str],
    description: str,
) -> None:
    invalid_columns = []
    for column in numeric_columns:
        converted = pd.to_numeric(data[column], errors="coerce")
        if converted.isna().any():
            invalid_columns.append(column)
    if invalid_columns:
        raise ValueError(
            f"{description} has nonnumeric values in: "
            + ", ".join(invalid_columns)
        )


def require_no_missing(
    data: pd.DataFrame,
    critical_columns: list[str],
    description: str,
) -> None:
    missing_columns = [
        column
        for column in critical_columns
        if data[column].isna().any() or (data[column].astype(str).str.strip() == "").any()
    ]
    if missing_columns:
        raise ValueError(
            f"{description} has missing critical values in: "
            + ", ".join(missing_columns)
        )


def require_no_duplicates(
    data: pd.DataFrame,
    key_column: str,
    description: str,
) -> None:
    duplicates = sorted(data.loc[data[key_column].duplicated(), key_column].tolist())
    if duplicates:
        raise ValueError(
            f"{description} has duplicate {key_column} values: "
            + ", ".join(duplicates)
        )


def validate_gpu_catalog(data: pd.DataFrame) -> None:
    require_columns(data, GPU_REQUIRED_COLUMNS, "GPU catalog")
    require_numeric(data, GPU_NUMERIC_COLUMNS, "GPU catalog")
    require_no_missing(data, GPU_CRITICAL_COLUMNS, "GPU catalog")
    require_no_duplicates(data, "gpu_name", "GPU catalog")


def validate_model_presets(data: pd.DataFrame) -> None:
    require_columns(data, MODEL_REQUIRED_COLUMNS, "Model presets")
    require_numeric(data, MODEL_NUMERIC_COLUMNS, "Model presets")
    require_no_missing(data, MODEL_CRITICAL_COLUMNS, "Model presets")
    require_no_duplicates(data, "preset_name", "Model presets")


def main() -> None:
    gpu_catalog = load_csv(GPU_CATALOG_PATH, "GPU catalog CSV")
    model_presets = load_csv(MODEL_PRESETS_PATH, "model presets CSV")

    validate_gpu_catalog(gpu_catalog)
    validate_model_presets(model_presets)

    print(f"GPU catalog rows: {len(gpu_catalog)}")
    print(f"Model preset rows: {len(model_presets)}")
    print("Preset validation passed.")


if __name__ == "__main__":
    main()
