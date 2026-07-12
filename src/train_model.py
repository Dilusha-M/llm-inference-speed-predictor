from pathlib import Path
import json
import os

import joblib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "llm_gpu_tps_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
MODEL_PATH = MODELS_DIR / "final_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_RESULTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"
)
ACTUAL_VS_PREDICTED_PATH = IMAGES_DIR / "actual_vs_predicted.png"
MODEL_COMPARISON_PATH = IMAGES_DIR / "model_comparison.png"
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
    "context_length",
]
CATEGORICAL_FEATURES = [
    "gpu_generation",
    "quantization",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_FEATURE_COLUMNS = [
    "gpu_name",
    "source",
    "model_family",
    "backend",
    "cuda_runtime_version",
    "nvidia_driver_version",
    "backend_version",
    "os_name",
    "is_placeholder",
    "measurement_type",
    "tokens_per_second",
    "tensor_cores",
    "is_moe",
    "prompt_tokens",
    "generated_tokens",
]
REQUIRED_COLUMNS = sorted(
    {
        TARGET,
        "gpu_name",
        "measurement_type",
        "is_placeholder",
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


def load_training_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_PATH}. Run python src/data_prep.py first."
        )

    data = pd.read_csv(DATASET_PATH)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Processed dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["is_placeholder"] = data["is_placeholder"].astype(str).str.lower().isin(
        ["true", "1", "yes", "y"]
    )

    generation_mask = (
        data["measurement_type"].astype(str).str.strip().str.lower() == "generation"
    )
    training_data = data[generation_mask & ~data["is_placeholder"] & data[TARGET].notna()]
    return training_data.copy()


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", make_one_hot_encoder(), CATEGORICAL_FEATURES),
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
        "split_type": "random",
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
        "split_type": "unseen_gpu",
        "train_index": train_index,
        "test_index": test_index,
        "held_out_gpus": sorted(test_gpu_set),
    }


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
    plt.title("Actual vs Predicted Generation Tokens per Second")
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PREDICTED_PATH, dpi=150)
    plt.close()


def save_model_comparison_plot(results: pd.DataFrame) -> None:
    plot_data = results.copy()
    plot_data["label"] = plot_data["split_type"] + "\n" + plot_data["model_name"]
    plt.figure(figsize=(12, 6))
    plt.bar(plot_data["label"], plot_data["MAE"])
    plt.xlabel("Split and model")
    plt.ylabel("MAE")
    plt.title("Model Comparison by MAE")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(MODEL_COMPARISON_PATH, dpi=150)
    plt.close()


def save_residual_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals, alpha=0.8)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted generation tokens per second")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(RESIDUAL_PLOT_PATH, dpi=150)
    plt.close()


def select_best_result(results: pd.DataFrame) -> pd.Series:
    unseen_gpu_results = results[results["split_type"] == "unseen_gpu"]
    if not unseen_gpu_results.empty:
        return unseen_gpu_results.sort_values("MAE", ascending=True).iloc[0]
    return results.sort_values("MAE", ascending=True).iloc[0]


def save_metadata(
    selected_model_name: str,
    selected_split_type: str,
    training_row_count: int,
) -> None:
    metadata = {
        "selected_model_name": selected_model_name,
        "selected_split_type": selected_split_type,
        "features_used": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "excluded": EXCLUDED_FEATURE_COLUMNS,
        },
        "target": TARGET,
        "training_row_count": training_row_count,
        "note": (
            "The target is generation tokens per second, and the dataset is based "
            "on one public benchmark source."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_final_model(data: pd.DataFrame, model_name: str) -> Pipeline:
    model = models_to_compare()[model_name]
    pipeline = build_pipeline(model)
    pipeline.fit(data[FEATURE_COLUMNS], data[TARGET])
    return pipeline


def train_and_compare() -> pd.DataFrame | None:
    data = load_training_data()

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
        selected_model_name=selected_model_name,
        selected_split_type=selected_split_type,
        training_row_count=len(data),
    )
    save_model_comparison_plot(results_df)
    save_actual_vs_predicted_plot(best_y_test, best_predictions)
    save_residual_plot(best_y_test, best_predictions)

    print("Model comparison:")
    print(results_df.to_string(index=False))
    print(f"\nSelected split: {selected_split_type}")
    print(f"Selected model: {selected_model_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")
    print(f"Saved comparison results to: {COMPARISON_RESULTS_PATH}")
    print(f"Saved plot to: {MODEL_COMPARISON_PATH}")
    print(f"Saved plot to: {ACTUAL_VS_PREDICTED_PATH}")
    print(f"Saved plot to: {RESIDUAL_PLOT_PATH}")

    return results_df


if __name__ == "__main__":
    train_and_compare()
