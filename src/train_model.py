from pathlib import Path
import json

import joblib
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
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "llm_gpu_tps_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
MODEL_PATH = MODELS_DIR / "final_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
ACTUAL_VS_PREDICTED_PATH = IMAGES_DIR / "actual_vs_predicted.png"
MODEL_COMPARISON_PATH = IMAGES_DIR / "model_comparison.png"
RESIDUAL_PLOT_PATH = IMAGES_DIR / "residual_plot.png"

TARGET = "tokens_per_second"
METADATA_ONLY_COLUMNS = [
    "gpu_name",
    "source",
    "cuda_runtime_version",
    "nvidia_driver_version",
    "backend_version",
    "os_name",
    "is_placeholder",
]
BASE_NUMERIC_FEATURES = [
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "model_size_b",
    "active_parameters_b",
    "context_length",
    "prompt_tokens",
    "generated_tokens",
]
BASE_CATEGORICAL_FEATURES = [
    "gpu_generation",
    "tensor_cores",
    "quantization",
    "backend",
    "is_moe",
]
EXPERIMENTS = {
    "Experiment A - without model_family": {
        "numeric_features": BASE_NUMERIC_FEATURES,
        "categorical_features": BASE_CATEGORICAL_FEATURES,
    },
    "Experiment B - with model_family": {
        "numeric_features": BASE_NUMERIC_FEATURES,
        "categorical_features": [*BASE_CATEGORICAL_FEATURES, "model_family"],
    },
}
REQUIRED_COLUMNS = sorted(
    {
        TARGET,
        "measurement_type",
        "is_placeholder",
        *BASE_NUMERIC_FEATURES,
        *BASE_CATEGORICAL_FEATURES,
        "model_family",
    }
)
MIN_ROWS_FOR_TRAINING = 20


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
    data["is_placeholder"] = data["is_placeholder"].astype(str).str.lower().isin(
        ["true", "1", "yes", "y"]
    )

    generation_mask = (
        data["measurement_type"].astype(str).str.strip().str.lower() == "generation"
    )
    training_data = data[generation_mask & data[TARGET].notna() & ~data["is_placeholder"]]
    return training_data.copy()


def build_pipeline(model, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", make_one_hot_encoder()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def save_actual_vs_predicted_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred)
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
    plot_data["label"] = plot_data["experiment_name"] + "\n" + plot_data["model_name"]
    plt.figure(figsize=(11, 6))
    plt.bar(plot_data["label"], plot_data["MAE"])
    plt.xlabel("Experiment and model")
    plt.ylabel("MAE")
    plt.title("Model Comparison by MAE")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(MODEL_COMPARISON_PATH, dpi=150)
    plt.close()


def save_residual_plot(y_true: pd.Series, y_pred: np.ndarray) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted generation tokens per second")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(RESIDUAL_PLOT_PATH, dpi=150)
    plt.close()


def models_to_compare() -> dict[str, object]:
    return {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }


def save_metadata(
    best_experiment_name: str,
    best_model_name: str,
    features_used: dict[str, list[str]],
    training_row_count: int,
) -> None:
    metadata = {
        "best_experiment_name": best_experiment_name,
        "best_model_name": best_model_name,
        "features_used": features_used,
        "target": TARGET,
        "training_row_count": training_row_count,
        "note": "Target is generation tokens per second only.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_and_compare() -> pd.DataFrame | None:
    data = load_training_data()

    if len(data) < MIN_ROWS_FOR_TRAINING:
        print("Not enough verified benchmark rows for meaningful training. Replace placeholder data first.")
        print(
            f"Usable verified generation rows: {len(data)}. "
            f"Minimum required: {MIN_ROWS_FOR_TRAINING}."
        )
        return None

    y = data[TARGET]
    results = []
    fitted_pipelines = {}
    test_sets = {}

    for experiment_name, feature_config in EXPERIMENTS.items():
        numeric_features = feature_config["numeric_features"]
        categorical_features = feature_config["categorical_features"]
        feature_columns = numeric_features + categorical_features

        X = data[feature_columns]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        for model_name, model in models_to_compare().items():
            pipeline = build_pipeline(model, numeric_features, categorical_features)
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            key = (experiment_name, model_name)
            results.append(
                {
                    "experiment_name": experiment_name,
                    "model_name": model_name,
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": rmse(y_test, predictions),
                    "R2": r2_score(y_test, predictions) if len(y_test) > 1 else np.nan,
                }
            )
            fitted_pipelines[key] = pipeline
            test_sets[key] = (y_test, predictions)

    results_df = pd.DataFrame(results).sort_values("MAE", ascending=True)
    best_row = results_df.iloc[0]
    best_key = (best_row["experiment_name"], best_row["model_name"])
    best_pipeline = fitted_pipelines[best_key]
    best_y_test, best_predictions = test_sets[best_key]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    save_metadata(
        best_experiment_name=best_row["experiment_name"],
        best_model_name=best_row["model_name"],
        features_used={
            "numeric": EXPERIMENTS[best_row["experiment_name"]]["numeric_features"],
            "categorical": EXPERIMENTS[best_row["experiment_name"]]["categorical_features"],
        },
        training_row_count=len(data),
    )
    save_actual_vs_predicted_plot(best_y_test, best_predictions)
    save_model_comparison_plot(results_df)
    save_residual_plot(best_y_test, best_predictions)

    print("Model comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest experiment: {best_row['experiment_name']}")
    print(f"Best model: {best_row['model_name']}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")
    print(f"Saved plot to: {ACTUAL_VS_PREDICTED_PATH}")
    print(f"Saved plot to: {MODEL_COMPARISON_PATH}")
    print(f"Saved plot to: {RESIDUAL_PLOT_PATH}")

    return results_df


if __name__ == "__main__":
    train_and_compare()
