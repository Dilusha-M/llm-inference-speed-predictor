from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CONTROLLED_XIONGJIEDAI_DATASET_PATH = (
    PROCESSED_DATA_DIR / "llm_gpu_tps_dataset.csv"
)
LLM_SPEED_DATASET_PATH = PROCESSED_DATA_DIR / "llm_speed_nvidia_standardized.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "combined_nvidia_decode_dataset.csv"

COMBINED_COLUMNS = [
    "gpu_name",
    "gpu_generation",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
    "model_name_raw",
    "model_family",
    "model_size_b",
    "active_parameters_b",
    "is_moe",
    "quantization",
    "backend",
    "workload",
    "context_length",
    "prompt_tokens",
    "generated_tokens",
    "tokens_per_second",
    "measurement_type",
    "source",
    "is_placeholder",
    "cpu_model",
    "cpu_cores",
    "system_ram_gb",
    "reported_vram_gb",
    "is_multi_gpu_detected",
    "skip_from_training",
    "skip_reason",
    "permalink",
    "received_at",
]


def load_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return pd.read_csv(path)


def standardize_controlled_xiongjiedai_dataset(
    controlled_xiongjiedai: pd.DataFrame,
) -> pd.DataFrame:
    controlled_xiongjiedai = controlled_xiongjiedai.copy()
    if "active_parameters_b" not in controlled_xiongjiedai:
        controlled_xiongjiedai["active_parameters_b"] = controlled_xiongjiedai[
            "model_size_b"
        ]
    if "is_moe" not in controlled_xiongjiedai:
        controlled_xiongjiedai["is_moe"] = "no"

    required_columns = [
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
        "active_parameters_b",
        "is_moe",
        "quantization",
        "backend",
        "context_length",
        "prompt_tokens",
        "generated_tokens",
        "tokens_per_second",
        "measurement_type",
        "source",
        "is_placeholder",
    ]
    missing_columns = [
        column for column in required_columns if column not in controlled_xiongjiedai
    ]
    if missing_columns:
        raise ValueError(
            "Controlled XiongjieDai benchmark dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    standardized = controlled_xiongjiedai.copy()
    standardized["model_name_raw"] = (
        standardized["model_family"].astype(str)
        + "-"
        + standardized["model_size_b"].astype(str)
        + "B"
    )
    standardized["workload"] = "llama-bench-generation"
    standardized["measurement_type"] = "generation"
    standardized["is_placeholder"] = False
    standardized["cpu_model"] = "unknown"
    standardized["cpu_cores"] = pd.NA
    standardized["system_ram_gb"] = pd.NA
    standardized["reported_vram_gb"] = standardized["vram_gb"]
    standardized["is_multi_gpu_detected"] = False
    standardized["skip_from_training"] = False
    standardized["skip_reason"] = ""
    standardized["permalink"] = "unknown"
    standardized["received_at"] = "unknown"
    return standardized[COMBINED_COLUMNS]


def standardize_llm_speed_dataset(llm_speed: pd.DataFrame) -> pd.DataFrame:
    llm_speed = llm_speed.copy()
    if "skip_from_training" not in llm_speed:
        llm_speed["skip_from_training"] = False
    if "skip_reason" not in llm_speed:
        llm_speed["skip_reason"] = ""

    missing_columns = [column for column in COMBINED_COLUMNS if column not in llm_speed]
    if missing_columns:
        raise ValueError(
            "LLM-speed standardized dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    return llm_speed[COMBINED_COLUMNS].copy()


def build_combined_dataset() -> pd.DataFrame:
    controlled_xiongjiedai = load_csv(
        CONTROLLED_XIONGJIEDAI_DATASET_PATH,
        "controlled XiongjieDai benchmark dataset",
    )
    llm_speed = load_csv(
        LLM_SPEED_DATASET_PATH,
        "standardized LLM-speed NVIDIA dataset",
    )

    controlled_xiongjiedai_standardized = standardize_controlled_xiongjiedai_dataset(
        controlled_xiongjiedai
    )
    llm_speed_standardized = standardize_llm_speed_dataset(llm_speed)
    combined = pd.concat(
        [controlled_xiongjiedai_standardized, llm_speed_standardized],
        ignore_index=True,
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(
        "Controlled XiongjieDai rows: "
        f"{len(controlled_xiongjiedai_standardized)}"
    )
    print(f"LLM-speed NVIDIA rows: {len(llm_speed_standardized)}")
    print(f"Combined NVIDIA rows: {len(combined)}")
    print(f"Sources: {sorted(combined['source'].dropna().unique().tolist())}")
    print(f"Saved combined NVIDIA decode-speed dataset to: {OUTPUT_PATH}")
    return combined


if __name__ == "__main__":
    build_combined_dataset()
