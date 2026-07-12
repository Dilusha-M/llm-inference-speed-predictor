from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
GPU_SPECS_PATH = RAW_DATA_DIR / "gpu_specs_raw.csv"
LLM_SPEED_PATH = RAW_DATA_DIR / "llm_speed_runs.csv"
FALLBACK_LLM_SPEED_PATH = RAW_DATA_DIR / "runs.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "llm_speed_nvidia_standardized.csv"
SKIPPED_ROWS_PATH = PROCESSED_DATA_DIR / "llm_speed_skipped_rows.csv"

REQUIRED_INPUT_COLUMNS = [
    "id",
    "permalink",
    "suite_version",
    "top_model_name",
    "top_backend",
    "top_workload",
    "accelerator_summary",
    "top_decode_tps",
    "received_at",
]
GPU_SPEC_COLUMNS = [
    "gpu_name",
    "gpu_generation",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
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
SKIPPED_COLUMNS = [
    "id",
    "permalink",
    "top_model_name",
    "top_backend",
    "top_workload",
    "accelerator_summary",
    "top_decode_tps",
    "received_at",
    "parsed_gpu_name",
    "skip_reason",
]
RAW_TRACE_COLUMNS = [
    "id",
    "top_model_name",
    "top_backend",
    "top_workload",
    "accelerator_summary",
    "top_decode_tps",
]

NVIDIA_CANDIDATE_RE = re.compile(
    r"\b(?:RTX|A100|H100|L40S|A40|NVIDIA|GeForce)\b", re.IGNORECASE
)
EXCLUDED_ACCELERATOR_RE = re.compile(
    r"\b(?:Apple|Mac|M1|M2|M3|M4|MLX|CPU-only|CPU only)\b", re.IGNORECASE
)
GPU_RE = re.compile(
    r"\b(?:NVIDIA\s+|GeForce\s+)?("
    r"RTX\s*\d{4}(?:\s*Ti)?|"
    r"A100(?:\s+\w+)?|H100(?:\s+\w+)?|L40S|A40"
    r")\b",
    re.IGNORECASE,
)
SAFE_MODEL_ALIASES = {
    "llama3.1": {
        "model_family": "LLaMA",
        "model_size_b": 8.0,
        "active_parameters_b": 8.0,
        "is_moe": "no",
    },
    "gpt-oss-20b": {
        "model_family": "Other",
        "model_size_b": 20.0,
        "active_parameters_b": 20.0,
        "is_moe": "no",
    },
}


def load_llm_speed_csv() -> pd.DataFrame:
    if LLM_SPEED_PATH.exists():
        path = LLM_SPEED_PATH
    elif FALLBACK_LLM_SPEED_PATH.exists():
        path = FALLBACK_LLM_SPEED_PATH
        print(
            f"Using fallback input: {path}. For the standard pipeline, place runs.csv at "
            f"{LLM_SPEED_PATH}."
        )
    else:
        raise FileNotFoundError(
            f"LLM-speed CSV not found. Place runs.csv at: {LLM_SPEED_PATH}"
        )

    data = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_INPUT_COLUMNS if column not in data]
    if missing_columns:
        raise ValueError(
            "LLM-speed CSV is missing required columns: " + ", ".join(missing_columns)
        )
    return data


def normalize_gpu_name(raw_name: str) -> str | None:
    name = re.sub(r"\s+", " ", raw_name.strip())
    name = re.sub(r"^(?:NVIDIA|GeForce)\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\bRTX\s*(\d{4})\b", r"RTX \1", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()

    upper_name = name.upper()
    if upper_name.startswith("RTX "):
        return name.upper().replace("RTX ", "RTX ", 1)
    if upper_name.startswith("A100"):
        return "A100" if upper_name == "A100" else name.upper()
    if upper_name.startswith("H100"):
        return "H100" if upper_name == "H100" else name.upper()
    if upper_name in {"L40S", "A40"}:
        return upper_name
    return None


def parse_first_gpu(summary: str) -> tuple[str | None, float | None]:
    match = GPU_RE.search(summary)
    if not match:
        return None, None

    gpu_name = normalize_gpu_name(match.group(1))
    vram_match = re.search(
        rf"{re.escape(match.group(0))}\s*\((\d+(?:\.\d+)?)\s*GB\)",
        summary,
        flags=re.IGNORECASE,
    )
    reported_vram_gb = float(vram_match.group(1)) if vram_match else None
    return gpu_name, reported_vram_gb


def is_multi_gpu_detected(summary: str) -> bool:
    gpu_matches = GPU_RE.findall(summary)
    if len(gpu_matches) > 1:
        return True
    gpu_match = GPU_RE.search(summary)
    if not gpu_match:
        return False

    gpu_segment = summary[: summary.find("+")] if "+" in summary else summary
    count_before_gpu = re.search(
        rf"\b(?:2|4|8)\s*x\s*{re.escape(gpu_match.group(0))}",
        gpu_segment,
        flags=re.IGNORECASE,
    )
    count_after_gpu = re.search(
        rf"{re.escape(gpu_match.group(0))}.*?(?:x\s*(?:2|4|8)|\*\s*(?:2|4|8))\b",
        gpu_segment,
        flags=re.IGNORECASE,
    )
    return bool(count_before_gpu or count_after_gpu)


def parse_system_fields(summary: str) -> tuple[str, float | None, float | None]:
    parts = [part.strip() for part in summary.split("+")]
    cpu_model = "unknown"
    cpu_cores = None
    system_ram_gb = None

    for part in parts[1:]:
        core_match = re.search(r"\((\d+)\s*c\)", part, flags=re.IGNORECASE)
        if core_match:
            cpu_cores = float(core_match.group(1))
            cpu_model = re.sub(r"\s*\(\d+\s*c\)\s*", "", part, flags=re.IGNORECASE)
            cpu_model = re.sub(r"\s+", " ", cpu_model).strip()

    ram_matches = re.findall(r"(\d+(?:\.\d+)?)\s*GB\b", summary, flags=re.IGNORECASE)
    if ram_matches:
        system_ram_gb = float(ram_matches[-1])

    return cpu_model, cpu_cores, system_ram_gb


def parse_model_family(model_name: str) -> str:
    name = model_name.lower()
    if "llama" in name:
        return "LLaMA"
    if "qwen" in name:
        return "Qwen"
    if "gemma" in name:
        return "Gemma"
    if "deepseek" in name:
        return "DeepSeek"
    if "phi" in name:
        return "Phi"
    if "mistral" in name or "codestral" in name:
        return "Mistral/Codestral"
    if re.search(r"\byi\b", name) or "yi-coder" in name:
        return "Yi"
    if "stable-code" in name:
        return "StableCode"
    return "Other"


def parse_model_size(model_name: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_name)
    return float(match.group(1)) if match else None


def parse_model_fields(model_name: str) -> dict[str, object] | None:
    alias = SAFE_MODEL_ALIASES.get(model_name.strip().lower())
    if alias is not None:
        return alias.copy()

    model_size_b = parse_model_size(model_name)
    if model_size_b is None:
        return None

    is_moe, active_parameters_b = parse_moe_fields(model_name, model_size_b)
    return {
        "model_family": parse_model_family(model_name),
        "model_size_b": model_size_b,
        "active_parameters_b": active_parameters_b,
        "is_moe": is_moe,
    }


def parse_moe_fields(model_name: str, model_size_b: float) -> tuple[str, float]:
    active_match = re.search(r"\bA(\d+(?:\.\d+)?)\s*[bB]\b", model_name)
    is_moe = bool(
        active_match
        or re.search(r"\bMoE\b", model_name, flags=re.IGNORECASE)
        or "mixtral" in model_name.lower()
    )
    active_parameters_b = float(active_match.group(1)) if active_match else model_size_b
    return ("yes" if is_moe else "no"), active_parameters_b


def parse_quantization(model_name: str) -> str:
    name = model_name.lower()
    if "q4_k_m" in name:
        return "Q4_K_M"
    if re.search(r"\bq8\b", name):
        return "Q8"
    if "f16" in name or "fp16" in name:
        return "F16"
    if "4bit" in name or "4-bit" in name:
        return "Q4/4bit"
    return "unknown"


def skipped_row(
    row: dict[str, object],
    parsed_gpu_name: str | None,
    skip_reason: str,
) -> dict[str, object]:
    return {
        "id": row.get("id"),
        "permalink": row.get("permalink"),
        "top_model_name": row.get("top_model_name"),
        "top_backend": row.get("top_backend"),
        "top_workload": row.get("top_workload"),
        "accelerator_summary": row.get("accelerator_summary"),
        "top_decode_tps": row.get("top_decode_tps"),
        "received_at": row.get("received_at"),
        "parsed_gpu_name": parsed_gpu_name,
        "skip_reason": skip_reason,
    }


def standardize_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    raw = raw.copy()
    raw["top_decode_tps"] = pd.to_numeric(raw["top_decode_tps"], errors="coerce")
    raw["top_backend"] = raw["top_backend"].replace("", pd.NA)
    raw["top_workload"] = raw["top_workload"].replace("", pd.NA)

    rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    counts = {
        "raw_rows": len(raw),
        "nvidia_candidate_rows": 0,
        "skipped_no_gpu": 0,
        "skipped_no_model_size": 0,
        "skipped_invalid_tps": 0,
        "skipped_non_nvidia_or_excluded": 0,
        "skipped_missing_backend_or_workload": 0,
    }

    for row in raw.to_dict("records"):
        summary = str(row.get("accelerator_summary", ""))
        gpu_name, reported_vram_gb = parse_first_gpu(summary)
        is_nvidia_candidate = bool(NVIDIA_CANDIDATE_RE.search(summary))
        is_excluded = bool(EXCLUDED_ACCELERATOR_RE.search(summary))
        tps = row["top_decode_tps"]

        if not is_nvidia_candidate or is_excluded:
            counts["skipped_non_nvidia_or_excluded"] += 1
            skipped_rows.append(
                skipped_row(row, gpu_name, "non_nvidia_or_excluded")
            )
            continue

        if pd.isna(tps) or float(tps) <= 0 or float(tps) >= 10000:
            counts["skipped_invalid_tps"] += 1
            skipped_rows.append(skipped_row(row, gpu_name, "invalid_tps"))
            continue

        if pd.isna(row["top_backend"]) or pd.isna(row["top_workload"]):
            counts["skipped_missing_backend_or_workload"] += 1
            skipped_rows.append(
                skipped_row(row, gpu_name, "missing_backend_or_workload")
            )
            continue

        counts["nvidia_candidate_rows"] += 1
        if gpu_name is None:
            counts["skipped_no_gpu"] += 1
            skipped_rows.append(skipped_row(row, gpu_name, "no_gpu_parsed"))
            continue

        model_name = str(row["top_model_name"])
        model_fields = parse_model_fields(model_name)
        if model_fields is None:
            counts["skipped_no_model_size"] += 1
            skipped_rows.append(skipped_row(row, gpu_name, "no_model_size_parsed"))
            continue

        cpu_model, cpu_cores, system_ram_gb = parse_system_fields(summary)

        rows.append(
            {
                "id": row["id"],
                "top_model_name": row["top_model_name"],
                "top_backend": row["top_backend"],
                "top_workload": row["top_workload"],
                "accelerator_summary": row["accelerator_summary"],
                "top_decode_tps": row["top_decode_tps"],
                "gpu_name": gpu_name,
                "model_name_raw": model_name,
                "model_family": model_fields["model_family"],
                "model_size_b": model_fields["model_size_b"],
                "active_parameters_b": model_fields["active_parameters_b"],
                "is_moe": model_fields["is_moe"],
                "quantization": parse_quantization(model_name),
                "backend": row["top_backend"],
                "workload": row["top_workload"],
                "context_length": pd.NA,
                "prompt_tokens": pd.NA,
                "generated_tokens": pd.NA,
                "tokens_per_second": row["top_decode_tps"],
                "measurement_type": "generation",
                "source": "llm-speed",
                "is_placeholder": False,
                "cpu_model": cpu_model,
                "cpu_cores": cpu_cores,
                "system_ram_gb": system_ram_gb,
                "reported_vram_gb": reported_vram_gb,
                "is_multi_gpu_detected": is_multi_gpu_detected(summary),
                "permalink": row["permalink"],
                "received_at": row["received_at"],
            }
        )

    standardized = pd.DataFrame(rows)
    skipped = pd.DataFrame(skipped_rows, columns=SKIPPED_COLUMNS)
    return standardized, skipped, counts


def merge_gpu_specs(standardized: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    gpu_specs = pd.read_csv(GPU_SPECS_PATH)
    missing_spec_columns = [column for column in GPU_SPEC_COLUMNS if column not in gpu_specs]
    if missing_spec_columns:
        raise ValueError(
            "GPU specs CSV is missing required columns: " + ", ".join(missing_spec_columns)
        )

    if standardized.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS), pd.DataFrame(columns=SKIPPED_COLUMNS), 0

    merged = standardized.merge(gpu_specs[GPU_SPEC_COLUMNS], on="gpu_name", how="left")
    required_specs = ["vram_gb", "cuda_cores", "memory_bandwidth_gbps", "tdp_watts"]
    missing_specs_mask = merged[required_specs].isna().any(axis=1)
    skipped_no_specs = int(missing_specs_mask.sum())
    skipped_specs = merged[missing_specs_mask].copy()
    skipped_specs_rows = [
        skipped_row(row, row.get("gpu_name"), "no_gpu_specs_found")
        for row in skipped_specs.to_dict("records")
    ]
    merged = merged[~missing_specs_mask].copy()
    reported_vram = pd.to_numeric(merged["reported_vram_gb"], errors="coerce")
    known_vram = pd.to_numeric(merged["vram_gb"], errors="coerce")
    vram_mismatch_mask = reported_vram.notna() & known_vram.notna() & (
        reported_vram > known_vram * 1.5
    )
    merged["skip_from_training"] = False
    merged["skip_reason"] = ""
    merged.loc[vram_mismatch_mask, "is_multi_gpu_detected"] = True
    merged.loc[vram_mismatch_mask, "skip_from_training"] = True
    merged.loc[
        vram_mismatch_mask, "skip_reason"
    ] = "reported_vram_exceeds_known_single_gpu_vram"
    return (
        merged[OUTPUT_COLUMNS],
        pd.DataFrame(skipped_specs_rows, columns=SKIPPED_COLUMNS),
        skipped_no_specs,
    )


def print_grouped_counts(title: str, counts: pd.Series) -> None:
    print(title)
    if counts.empty:
        print("- none")
        return
    for name, count in counts.items():
        print(f"- {name}: {count}")


def print_summary(
    data: pd.DataFrame,
    skipped: pd.DataFrame,
    counts: dict[str, int],
    skipped_no_specs: int,
) -> None:
    print(f"Raw row count: {counts['raw_rows']}")
    print(f"NVIDIA candidate row count: {counts['nvidia_candidate_rows']}")
    print(f"Rows skipped because no GPU parsed: {counts['skipped_no_gpu']}")
    print(f"Rows skipped because no model size parsed: {counts['skipped_no_model_size']}")
    print(f"Rows skipped because no GPU specs found: {skipped_no_specs}")
    print(f"Rows skipped because TPS is invalid: {counts['skipped_invalid_tps']}")
    print(
        "Rows skipped because accelerator is non-NVIDIA or excluded: "
        f"{counts['skipped_non_nvidia_or_excluded']}"
    )
    if counts["skipped_missing_backend_or_workload"]:
        print(
            "Rows skipped because backend/workload is missing: "
            f"{counts['skipped_missing_backend_or_workload']}"
        )
    print(f"Final standardized row count: {len(data)}")
    print(f"Unique GPU names: {sorted(data['gpu_name'].dropna().unique().tolist())}")
    print(
        f"Unique model families: {sorted(data['model_family'].dropna().unique().tolist())}"
    )
    print(f"Unique backends: {sorted(data['backend'].dropna().unique().tolist())}")
    print(f"Unique workloads: {sorted(data['workload'].dropna().unique().tolist())}")
    if not data.empty:
        tps = pd.to_numeric(data["tokens_per_second"], errors="coerce")
        print(
            "Min/max/mean top_decode_tps: "
            f"{tps.min():.2f} / {tps.max():.2f} / {tps.mean():.2f}"
        )
    print_grouped_counts(
        "Imported GPU counts:",
        data["gpu_name"].value_counts().sort_index() if not data.empty else pd.Series(dtype=int),
    )
    print_grouped_counts(
        "Skipped-row summary by reason:",
        (
            skipped["skip_reason"].value_counts().sort_index()
            if not skipped.empty
            else pd.Series(dtype=int)
        ),
    )
    print_grouped_counts(
        "Skipped GPU counts:",
        (
            skipped["parsed_gpu_name"].fillna("unknown").value_counts().sort_index()
            if not skipped.empty
            else pd.Series(dtype=int)
        ),
    )
    print_grouped_counts(
        "Skipped model-name counts:",
        (
            skipped["top_model_name"].fillna("unknown").value_counts().sort_index()
            if not skipped.empty
            else pd.Series(dtype=int)
        ),
    )


def main() -> None:
    raw = load_llm_speed_csv()
    standardized, skipped, counts = standardize_rows(raw)
    merged, skipped_no_specs_rows, skipped_no_specs = merge_gpu_specs(standardized)
    all_skipped = pd.concat([skipped, skipped_no_specs_rows], ignore_index=True)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)
    all_skipped.to_csv(SKIPPED_ROWS_PATH, index=False)
    print(f"Saved standardized LLM-speed dataset to: {OUTPUT_PATH}")
    print(f"Saved skipped LLM-speed rows to: {SKIPPED_ROWS_PATH}")
    print_summary(merged, all_skipped, counts, skipped_no_specs)


if __name__ == "__main__":
    main()
