from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATHS = {
    "controlled_xiongjiedai": PROJECT_ROOT
    / "data"
    / "processed"
    / "llm_gpu_tps_dataset.csv",
    "llm_speed_nvidia": PROJECT_ROOT
    / "data"
    / "processed"
    / "llm_speed_nvidia_standardized.csv",
    "combined_nvidia": PROJECT_ROOT
    / "data"
    / "processed"
    / "combined_nvidia_decode_dataset.csv",
}
DATASET_ALIASES = {
    "old": "controlled_xiongjiedai",
    "llm_speed": "llm_speed_nvidia",
    "combined": "combined_nvidia",
}
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
MODEL_PATH = MODELS_DIR / "final_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_RESULTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"
)
ACTUAL_VS_PREDICTED_PATH = IMAGES_DIR / "actual_vs_predicted.png"
MODEL_COMPARISON_PATH = IMAGES_DIR / "model_comparison.png"
MODEL_COMPARISON_CLEAN_PATH = IMAGES_DIR / "model_comparison_clean.png"
RESIDUAL_PLOT_PATH = IMAGES_DIR / "residual_plot.png"

TARGET = "tokens_per_second"
NUMERIC_FEATURES = [
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "model_size_b",
    "active_parameters_b",
    "cpu_cores",
    "system_ram_gb",
]
CATEGORICAL_FEATURES = [
    "gpu_generation",
    "tensor_cores",
    "model_family",
    "is_moe",
    "quantization",
    "backend",
    "workload",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_FEATURE_COLUMNS = [
    "gpu_name",
    "source",
    "permalink",
    "received_at",
    "model_name_raw",
    "measurement_type",
    "is_placeholder",
    "skip_from_training",
    "skip_reason",
    "tokens_per_second",
    "cuda_runtime_version",
    "nvidia_driver_version",
    "backend_version",
    "os_name",
]
REQUIRED_GPU_SPEC_COLUMNS = [
    "vram_gb",
    "cuda_cores",
    "memory_bandwidth_gbps",
    "tdp_watts",
]
REQUIRED_TRAINING_COLUMNS = sorted(
    {
        TARGET,
        "gpu_name",
        "measurement_type",
        "is_placeholder",
        "source",
        "model_size_b",
        "active_parameters_b",
        *FEATURE_COLUMNS,
    }
)
RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_ROWS_FOR_TRAINING = 2


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_numeric_imputer() -> SimpleImputer:
    try:
        return SimpleImputer(strategy="median", keep_empty_features=True)
    except TypeError:
        return SimpleImputer(strategy="median")


def placeholder_mask(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def canonical_dataset_mode(dataset_mode: str) -> str:
    return DATASET_ALIASES.get(dataset_mode, dataset_mode)


def standardize_controlled_xiongjiedai_for_training(data: pd.DataFrame) -> pd.DataFrame:
    standardized = data.copy()
    if "workload" not in standardized:
        standardized["workload"] = "llama-bench-generation"
    if "cpu_cores" not in standardized:
        standardized["cpu_cores"] = pd.NA
    if "system_ram_gb" not in standardized:
        standardized["system_ram_gb"] = pd.NA
    if "source" not in standardized:
        standardized["source"] = "XiongjieDai/GPU-Benchmarks-on-LLM-Inference"
    return standardized


def load_training_data(dataset_mode: str) -> tuple[pd.DataFrame, int]:
    dataset_mode = canonical_dataset_mode(dataset_mode)
    dataset_path = DATASET_PATHS[dataset_mode]
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {dataset_path}. "
            "Run the matching import/build command first."
        )

    data = pd.read_csv(dataset_path)
    raw_row_count = len(data)
    if dataset_mode == "controlled_xiongjiedai":
        data = standardize_controlled_xiongjiedai_for_training(data)

    missing_columns = [
        column for column in REQUIRED_TRAINING_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["is_placeholder"] = placeholder_mask(data["is_placeholder"])
    generation_mask = (
        data["measurement_type"].astype(str).str.strip().str.lower() == "generation"
    )
    required_gpu_specs_mask = data[REQUIRED_GPU_SPEC_COLUMNS].notna().all(axis=1)
    if "skip_from_training" in data.columns:
        skip_from_training_mask = placeholder_mask(data["skip_from_training"])
    else:
        skip_from_training_mask = pd.Series(False, index=data.index)

    training_data = data[
        generation_mask
        & ~data["is_placeholder"]
        & ~skip_from_training_mask
        & data[TARGET].notna()
        & required_gpu_specs_mask
        & data["model_size_b"].notna()
        & data["active_parameters_b"].notna()
    ].copy()

    for column in CATEGORICAL_FEATURES:
        training_data[column] = (
            training_data[column].astype("string").fillna("unknown").replace("", "unknown")
        )
    return training_data, raw_row_count - len(training_data)


def build_pipeline(model) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", make_numeric_imputer()),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def models_to_compare() -> dict[str, object]:
    return {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }


def create_random_split(data: pd.DataFrame) -> dict[str, object]:
    train_index, test_index = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return {
        "split_type": "random_split",
        "train_index": train_index,
        "test_index": test_index,
    }


def create_unseen_gpu_split(data: pd.DataFrame) -> dict[str, object] | None:
    unique_gpus = np.array(data["gpu_name"].dropna().unique().tolist())
    if len(unique_gpus) < 2:
        return None

    _, test_gpus = train_test_split(
        unique_gpus, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    test_gpu_set = set(test_gpus)
    test_mask = data["gpu_name"].isin(test_gpu_set)
    train_index = data.index[~test_mask]
    test_index = data.index[test_mask]

    if len(train_index) == 0 or len(test_index) == 0:
        return None

    return {
        "split_type": "unseen_gpu_split",
        "train_index": train_index,
        "test_index": test_index,
        "held_out_gpus": sorted(test_gpu_set),
    }


def short_source_name(source: str) -> str:
    if source == "llm-speed":
        return "llm_speed"
    if "XiongjieDai" in source:
        return "xiongjiedai"
    return reformat_source_label(source)


def reformat_source_label(source: str) -> str:
    return (
        source.lower()
        .replace("/", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )[:40]


def create_source_splits(data: pd.DataFrame) -> list[dict[str, object]]:
    sources = sorted(data["source"].dropna().astype(str).unique().tolist())
    if len(sources) < 2:
        print("Source split is not meaningful; fewer than two sources are present.")
        return []

    splits = []
    for train_source in sources:
        for test_source in sources:
            if train_source == test_source:
                continue
            train_index = data.index[data["source"].astype(str) == train_source]
            test_index = data.index[data["source"].astype(str) == test_source]
            if len(train_index) == 0 or len(test_index) == 0:
                continue
            splits.append(
                {
                    "split_type": (
                        f"source_split_{short_source_name(train_source)}_to_"
                        f"{short_source_name(test_source)}"
                    ),
                    "train_index": train_index,
                    "test_index": test_index,
                    "train_source": train_source,
                    "test_source": test_source,
                }
            )
    return splits


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_predictions(
    split_type: str,
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    train_rows: int,
    test_rows: int,
) -> dict[str, object]:
    return {
        "split_type": split_type,
        "model_name": model_name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "train_rows": train_rows,
        "test_rows": test_rows,
    }


def train_and_evaluate_split(
    data: pd.DataFrame,
    split: dict[str, object],
) -> tuple[list[dict[str, object]], dict[tuple[str, str], tuple[pd.Series, np.ndarray]]]:
    train_index = split["train_index"]
    test_index = split["test_index"]
    X_train = data.loc[train_index, FEATURE_COLUMNS]
    X_test = data.loc[test_index, FEATURE_COLUMNS]
    y_train = data.loc[train_index, TARGET]
    y_test = data.loc[test_index, TARGET]

    results = []
    predictions_by_key = {}
    for model_name, model in models_to_compare().items():
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        split_type = str(split["split_type"])
        results.append(
            evaluate_predictions(
                split_type=split_type,
                model_name=model_name,
                y_true=y_test,
                y_pred=predictions,
                train_rows=len(X_train),
                test_rows=len(X_test),
            )
        )
        predictions_by_key[(split_type, model_name)] = (y_test, predictions)

    return results, predictions_by_key


def save_actual_vs_predicted_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred, alpha=0.8)
    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")
    plt.xlabel("Actual tokens per second")
    plt.ylabel("Predicted tokens per second")
    plt.title("Actual vs Predicted Decode Tokens per Second")
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PREDICTED_PATH, dpi=150)
    plt.close()


def save_model_comparison_plot(
    results: pd.DataFrame,
    output_path: Path = MODEL_COMPARISON_PATH,
) -> None:
    plot_data = results.copy()
    if plot_data.empty:
        print(f"No model comparison rows to plot for: {output_path}")
        return
    plot_data["label"] = plot_data["split_type"] + "\n" + plot_data["model_name"]
    plt.figure(figsize=(12, 6))
    plt.bar(plot_data["label"], plot_data["MAE"])
    plt.xlabel("Split and model")
    plt.ylabel("MAE")
    plt.title("Model Comparison by MAE")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_clean_model_comparison_plot(results: pd.DataFrame) -> None:
    clean_results = results[
        results["split_type"].isin(["random_split", "unseen_gpu_split"])
    ].copy()
    save_model_comparison_plot(clean_results, MODEL_COMPARISON_CLEAN_PATH)


def save_residual_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals, alpha=0.8)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted decode tokens per second")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(RESIDUAL_PLOT_PATH, dpi=150)
    plt.close()


def select_best_result(results: pd.DataFrame) -> pd.Series:
    unseen_gpu_results = results[results["split_type"] == "unseen_gpu_split"]
    if not unseen_gpu_results.empty:
        return unseen_gpu_results.sort_values("MAE", ascending=True).iloc[0]
    random_results = results[results["split_type"] == "random_split"]
    if not random_results.empty:
        return random_results.sort_values("MAE", ascending=True).iloc[0]
    return results.sort_values("MAE", ascending=True).iloc[0]


def save_metadata(
    dataset_mode: str,
    selected_model_name: str,
    selected_split_type: str,
    training_row_count: int,
    excluded_row_count: int,
) -> None:
    metadata = {
        "dataset_mode": dataset_mode,
        "selected_model_name": selected_model_name,
        "selected_split_type": selected_split_type,
        "selected_features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "excluded": EXCLUDED_FEATURE_COLUMNS,
        },
        "target": TARGET,
        "training_row_count": training_row_count,
        "excluded_row_count": excluded_row_count,
        "note": "Target is decode/generation tokens per second.",
        "limitation": (
            "The combined dataset merges a controlled XiongjieDai benchmark source "
            "with an LLM-speed NVIDIA benchmark source, so benchmark methodology "
            "differences may affect cross-source generalization."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_final_model(data: pd.DataFrame, model_name: str) -> Pipeline:
    model = models_to_compare()[model_name]
    pipeline = build_pipeline(model)
    pipeline.fit(data[FEATURE_COLUMNS], data[TARGET])
    return pipeline


def train_and_compare(dataset_mode: str = "combined_nvidia") -> pd.DataFrame | None:
    dataset_mode = canonical_dataset_mode(dataset_mode)
    data, excluded_row_count = load_training_data(dataset_mode)

    if len(data) < MIN_ROWS_FOR_TRAINING:
        print("Not enough verified benchmark rows for training.")
        print(
            f"Usable verified generation rows: {len(data)}. "
            f"Minimum required: {MIN_ROWS_FOR_TRAINING}."
        )
        return None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    splits = [create_random_split(data)]
    unseen_gpu_split = create_unseen_gpu_split(data)
    if unseen_gpu_split is not None:
        splits.append(unseen_gpu_split)
    else:
        print("Unseen-GPU split failed; final selection will fall back to random split.")

    if dataset_mode == "combined_nvidia":
        splits.extend(create_source_splits(data))

    results = []
    predictions_by_key = {}
    for split in splits:
        split_results, split_predictions = train_and_evaluate_split(data, split)
        results.extend(split_results)
        predictions_by_key.update(split_predictions)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        ["split_type", "MAE"], ascending=[True, True]
    ).reset_index(drop=True)
    results_df.to_csv(COMPARISON_RESULTS_PATH, index=False)

    best_row = select_best_result(results_df)
    selected_model_name = str(best_row["model_name"])
    selected_split_type = str(best_row["split_type"])
    best_y_test, best_predictions = predictions_by_key[
        (selected_split_type, selected_model_name)
    ]

    final_pipeline = train_final_model(data, selected_model_name)
    joblib.dump(final_pipeline, MODEL_PATH)
    save_metadata(
        dataset_mode=dataset_mode,
        selected_model_name=selected_model_name,
        selected_split_type=selected_split_type,
        training_row_count=len(data),
        excluded_row_count=excluded_row_count,
    )
    save_model_comparison_plot(results_df)
    save_clean_model_comparison_plot(results_df)
    save_actual_vs_predicted_plot(best_y_test, best_predictions)
    save_residual_plot(best_y_test, best_predictions)

    print("Model comparison:")
    print(results_df.to_string(index=False))
    print(f"\nDataset mode: {dataset_mode}")
    print(f"Selected split: {selected_split_type}")
    print(f"Selected model: {selected_model_name}")
    print(f"Training rows: {len(data)}")
    print(f"Excluded rows: {excluded_row_count}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")
    print(f"Saved comparison results to: {COMPARISON_RESULTS_PATH}")
    print(f"Saved plot to: {MODEL_COMPARISON_PATH}")
    print(f"Saved plot to: {MODEL_COMPARISON_CLEAN_PATH}")
    print(f"Saved plot to: {ACTUAL_VS_PREDICTED_PATH}")
    print(f"Saved plot to: {RESIDUAL_PLOT_PATH}")

    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=sorted(set(DATASET_PATHS) | set(DATASET_ALIASES)),
        default="combined_nvidia",
        help="Dataset mode to train on.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_compare(dataset_mode=args.dataset)
