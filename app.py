from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="LLM Decode Speed Predictor", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
GPU_CATALOG_PATH = PROJECT_ROOT / "data" / "presets" / "gpu_catalog.csv"
MODEL_PRESETS_PATH = PROJECT_ROOT / "data" / "presets" / "model_presets.csv"
GENERAL_LIMITATION_TEXT = (
    "Prediction estimates benchmark-style decode/generation speed for NVIDIA GPU "
    "systems. Real speed can vary due to driver version, CUDA version, backend "
    "version, prompt length, context length, thermal limits, power limits, and "
    "benchmark methodology."
)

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

GPU_FEATURES = [
    "gpu_generation",
    "vram_gb",
    "cuda_cores",
    "memory_bus_bits",
    "memory_bandwidth_gbps",
    "tdp_watts",
    "tensor_cores",
]
MODEL_FEATURES = [
    "model_family",
    "model_size_b",
    "active_parameters_b",
    "is_moe",
    "quantization",
    "backend",
    "workload",
]

GPU_GENERATION_OPTIONS = ["Ampere", "Ada", "Hopper", "Blackwell", "Pascal", "Turing"]
TENSOR_CORE_OPTIONS = ["yes", "no"]
MODEL_FAMILY_OPTIONS = [
    "LLaMA",
    "Qwen",
    "Gemma",
    "DeepSeek",
    "Phi",
    "Mistral/Codestral",
    "Yi",
    "StableCode",
    "Other",
]
MOE_OPTIONS = ["no", "yes"]
QUANTIZATION_OPTIONS = ["Q4_K_M", "F16", "Q8", "Q4/4bit", "unknown"]
BACKEND_OPTIONS = ["llama.cpp CUDA", "llama.cpp", "ollama"]
WORKLOAD_OPTIONS = [
    "llama-bench-generation",
    "chat-short",
    "chat-long",
    "agent-trace",
    "concurrent-decode",
]
DEFAULT_GPU_LABEL = "RTX 3060 12GB - Ampere - GeForce"
DEFAULT_MODEL_PRESET = "Llama 3.1 8B Q4"
TRAINING_GPU_GENERATIONS = {"Ampere", "Ada", "Hopper", "Blackwell"}
TRAINING_GPU_NAMES = {
    "RTX 3070",
    "RTX 3080",
    "RTX 3080 Ti",
    "RTX 4070 Ti",
    "RTX 4080",
    "RTX 3090",
    "RTX 4090",
    "RTX 4000 Ada",
    "RTX 5000 Ada",
    "RTX A6000",
    "RTX 6000 Ada",
    "A40",
    "L40S",
    "A100 PCIe",
    "A100 SXM",
    "H100 PCIe",
    "RTX 5090",
}
COMMON_BACKEND_WORKLOADS = {
    ("llama.cpp CUDA", "llama-bench-generation"),
    ("llama.cpp", "chat-short"),
    ("llama.cpp", "chat-long"),
    ("llama.cpp", "agent-trace"),
    ("llama.cpp", "concurrent-decode"),
    ("ollama", "chat-short"),
    ("ollama", "chat-long"),
    ("ollama", "agent-trace"),
    ("ollama", "concurrent-decode"),
}


def usability_label(tokens_per_second: float) -> str:
    if tokens_per_second < 1:
        return "Not practical"
    if tokens_per_second < 5:
        return "Very slow"
    if tokens_per_second < 15:
        return "Slow but usable"
    if tokens_per_second < 40:
        return "Good"
    return "Fast"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_gpu_catalog() -> pd.DataFrame:
    return pd.read_csv(GPU_CATALOG_PATH)


@st.cache_data
def load_model_presets() -> pd.DataFrame:
    return pd.read_csv(MODEL_PRESETS_PATH)


def bool_from_value(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def training_gpu_key(gpu_name: str) -> str:
    name = str(gpu_name).strip()
    for suffix in [
        " 4GB",
        " 6GB",
        " 8GB",
        " 10GB",
        " 11GB",
        " 12GB",
        " 16GB",
        " 20GB",
        " 24GB",
        " 32GB",
        " 40GB",
        " 48GB",
        " 80GB",
        " 96GB",
    ]:
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def estimate_model_memory_gb(
    model_size_b: float,
    quantization: str,
    context_overhead_gb: float = 1.5,
) -> float:
    bytes_per_parameter = {
        "F16": 2.0,
        "Q8": 1.0,
        "Q4_K_M": 0.55,
        "Q4/4bit": 0.55,
        "unknown": 0.75,
    }.get(str(quantization), 0.75)
    weight_memory_gb = float(model_size_b) * bytes_per_parameter
    overhead_gb = max(1.0, weight_memory_gb * 0.15)
    return weight_memory_gb + overhead_gb + context_overhead_gb


def recommended_model_guidance(vram_gb: float) -> str:
    if vram_gb <= 4:
        return "Recommended: 0.8B to 3B Q4 models"
    if vram_gb <= 6:
        return "Recommended: 2B to 4B Q4 models"
    if vram_gb <= 8:
        return "Recommended: 3B to 8B Q4 models"
    if vram_gb <= 12:
        return "Recommended: 7B to 14B Q4 models"
    if vram_gb <= 16:
        return "Recommended: 8B to 27B Q4 models, depending on context"
    if vram_gb <= 24:
        return "Recommended: 14B to 35B Q4, some 70B with offload may be slow"
    return "Recommended: larger Q4 models may be possible"


def prediction_confidence(
    gpu_name: str,
    gpu_generation: str,
    vram_gb: float,
    model_size_b: float,
    quantization: str,
    backend: str,
    workload: str,
    is_laptop: bool,
    estimated_memory_gb: float,
) -> str:
    confidence = "Higher"
    if (
        gpu_generation not in TRAINING_GPU_GENERATIONS
        or gpu_name not in TRAINING_GPU_NAMES
        or model_size_b < 3
        or model_size_b > 70
        or quantization == "unknown"
    ):
        confidence = "Medium"
    if (
        vram_gb < 8
        or estimated_memory_gb > vram_gb * 0.85
        or (backend, workload) not in COMMON_BACKEND_WORKLOADS
        or is_laptop
    ):
        confidence = "Low"
    return confidence


def gpu_label(row: pd.Series) -> str:
    segment = "Laptop" if bool_from_value(row["is_laptop"]) else row["gpu_segment"]
    return (
        f"{row['gpu_name']} - {row['gpu_generation']} - {segment}"
    )


def apply_values(values: dict[str, object]) -> None:
    for key, value in values.items():
        st.session_state[key] = value


def apply_gpu_preset(row: pd.Series) -> None:
    apply_values({feature: row[feature] for feature in GPU_FEATURES})


def apply_model_preset(row: pd.Series) -> None:
    apply_values({feature: row[feature] for feature in MODEL_FEATURES})


def require_files() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Model files not found. Please run python src/train_model.py --dataset "
            "combined_nvidia first."
        )
        st.stop()
    if not GPU_CATALOG_PATH.exists():
        st.error(f"GPU preset file not found: {GPU_CATALOG_PATH}")
        st.stop()
    if not MODEL_PRESETS_PATH.exists():
        st.error(f"Model preset file not found: {MODEL_PRESETS_PATH}")
        st.stop()


def feasibility_status(is_feasible: bool, is_near_vram_limit: bool) -> str:
    if not is_feasible:
        return "not feasible"
    if is_near_vram_limit:
        return "near limit"
    return "feasible"


def preset_warning_messages(selected_gpu: pd.Series, selected_model: pd.Series) -> list[str]:
    messages = []
    if bool_from_value(selected_gpu["is_laptop"]):
        messages.append(
            "Laptop GPU performance varies strongly by configured TGP and cooling. "
            "Adjust TDP watts if known."
        )
    if (
        selected_gpu["gpu_generation"] == "Blackwell"
        or "RTX 50" in str(selected_gpu["gpu_name"])
        or "RTX PRO" in str(selected_gpu["gpu_name"])
    ):
        messages.append(
            "Newest-generation GPU predictions may be less reliable if similar rows "
            "were limited in the training data."
        )
    if selected_gpu["gpu_generation"] in {"Pascal", "Turing"}:
        messages.append(
            "This GPU generation is outside or underrepresented in the training "
            "dataset. Prediction is an extrapolation."
        )
    if float(selected_gpu["vram_gb"]) < 8:
        messages.append(
            "GPUs below 8GB VRAM are underrepresented in the training data. "
            "Prediction confidence is low."
        )
    if float(selected_model["model_size_b"]) < 3:
        messages.append(
            "Very small models are underrepresented in the training dataset. "
            "Prediction confidence is low."
        )
    if float(selected_model["model_size_b"]) > 70:
        messages.append(
            "Very large models are underrepresented in the training dataset. "
            "Prediction confidence is low."
        )
    return messages


def prediction_warning_messages(
    gpu_generation: str,
    vram_gb: float,
    model_size_b: float,
    is_moe: str,
    is_feasible: bool,
    is_near_vram_limit: bool,
    force_prediction: bool,
) -> list[str]:
    messages = []
    if force_prediction and not is_feasible:
        messages.append(
            "This prediction may be unreliable because feasibility check failed."
        )
    if is_near_vram_limit:
        messages.append(
            "This model is close to the selected GPU VRAM limit. Real speed may be "
            "lower due to memory pressure or offloading."
        )
    if gpu_generation in {"Pascal", "Turing"}:
        messages.append(
            "This GPU generation is outside or underrepresented in the training "
            "dataset. Prediction is an extrapolation."
        )
    if float(vram_gb) < 8:
        messages.append(
            "GPUs below 8GB VRAM are underrepresented in the training data. "
            "Prediction confidence is low."
        )
    if float(model_size_b) < 3:
        messages.append(
            "Very small models are underrepresented in the training dataset. "
            "Prediction confidence is low."
        )
    if float(model_size_b) > 70:
        messages.append(
            "Very large models are underrepresented in the training dataset. "
            "Prediction confidence is low."
        )
    if is_moe == "yes":
        messages.append(
            "For MoE models, active parameters affect compute cost, but total model "
            "size affects memory requirement. This feasibility check uses total model "
            "size."
        )
        messages.append(
            "MoE model predictions use active parameter count as a feature, but real "
            "performance can vary depending on expert routing and backend support."
        )
    return messages


st.title("LLM Decode Speed Predictor for NVIDIA GPUs")
st.caption("Predict benchmark-style local LLM decode/generation tokens per second.")

require_files()
model = load_model()
metadata = load_metadata()
gpu_catalog = load_gpu_catalog()
model_presets = load_model_presets()

gpu_catalog = gpu_catalog.copy()
gpu_catalog["label"] = gpu_catalog.apply(gpu_label, axis=1)
gpu_label_to_index = {
    label: index for index, label in enumerate(gpu_catalog["label"].tolist())
}
model_preset_names = model_presets["preset_name"].tolist()

with st.sidebar:
    st.subheader("Model metadata")
    st.caption(f"Dataset mode: {metadata.get('dataset_mode', 'unknown')}")
    st.caption(f"Selected model: {metadata.get('selected_model_name', 'unknown')}")
    st.caption(f"Selection split: {metadata.get('selected_split_type', 'unknown')}")
    st.caption(f"Target: {metadata.get('target', 'unknown')}")
    st.caption(f"Training rows: {metadata.get('training_row_count', 'unknown')}")
    st.caption(f"Excluded rows: {metadata.get('excluded_row_count', 'unknown')}")
    if metadata.get("selected_split_type") == "unseen_gpu_split":
        st.info("Final model selection is based on unseen_gpu_split.")

st.subheader("Presets")
gpu_labels = gpu_catalog["label"].tolist()
preset_left, preset_right = st.columns(2)
with preset_left:
    gpu_preset_label = st.selectbox(
        "GPU preset",
        gpu_labels,
        index=(
            gpu_labels.index(DEFAULT_GPU_LABEL)
            if DEFAULT_GPU_LABEL in gpu_labels
            else 0
        ),
    )
with preset_right:
    model_preset_name = st.selectbox(
        "Model preset",
        model_preset_names,
        index=(
            model_preset_names.index(DEFAULT_MODEL_PRESET)
            if DEFAULT_MODEL_PRESET in model_preset_names
            else 0
        ),
    )

selected_gpu = gpu_catalog.loc[gpu_label_to_index[gpu_preset_label]]
selected_model_preset = model_presets.loc[
    model_presets["preset_name"] == model_preset_name
].iloc[0]

if st.session_state.get("applied_gpu_preset") != gpu_preset_label:
    apply_gpu_preset(selected_gpu)
    st.session_state["applied_gpu_preset"] = gpu_preset_label

if st.session_state.get("applied_model_preset") != model_preset_name:
    apply_model_preset(selected_model_preset)
    st.session_state["applied_model_preset"] = model_preset_name

st.info(recommended_model_guidance(float(selected_gpu["vram_gb"])))

with st.expander("Preset notes", expanded=False):
    preset_notes = pd.DataFrame(
        [
            {
                "preset": "GPU",
                "name": selected_gpu["gpu_name"],
                "notes": selected_gpu.get("notes", ""),
            },
            {
                "preset": "Model",
                "name": selected_model_preset["preset_name"],
                "notes": selected_model_preset.get("notes", ""),
            },
        ]
    )
    st.dataframe(
        preset_notes.fillna("").astype(str),
        hide_index=True,
        width="stretch",
    )

with st.form("prediction_form"):
    if "cpu_cores" not in st.session_state:
        st.session_state["cpu_cores"] = 16.0
    if "system_ram_gb" not in st.session_state:
        st.session_state["system_ram_gb"] = 64.0

    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.subheader("GPU")
        gpu_row1_col1, gpu_row1_col2 = st.columns(2)
        with gpu_row1_col1:
            gpu_generation = st.selectbox(
                "GPU generation",
                GPU_GENERATION_OPTIONS,
                key="gpu_generation",
            )
        with gpu_row1_col2:
            tensor_cores = st.selectbox(
                "Tensor cores",
                TENSOR_CORE_OPTIONS,
                key="tensor_cores",
            )

        gpu_row2_col1, gpu_row2_col2 = st.columns(2)
        with gpu_row2_col1:
            vram_gb = st.number_input("VRAM GB", min_value=1.0, key="vram_gb")
        with gpu_row2_col2:
            cuda_cores = st.number_input(
                "CUDA cores", min_value=1, key="cuda_cores"
            )

        gpu_row3_col1, gpu_row3_col2 = st.columns(2)
        with gpu_row3_col1:
            memory_bus_bits = st.number_input(
                "Memory bus bits", min_value=1, key="memory_bus_bits"
            )
        with gpu_row3_col2:
            memory_bandwidth_gbps = st.number_input(
                "Memory bandwidth GB/s",
                min_value=1.0,
                key="memory_bandwidth_gbps",
            )

        tdp_watts = st.number_input("TDP watts", min_value=1.0, key="tdp_watts")

        st.divider()
        st.subheader("System")
        system_col1, system_col2 = st.columns(2)
        with system_col1:
            cpu_cores = st.number_input(
                "CPU cores", min_value=1.0, key="cpu_cores"
            )
        with system_col2:
            system_ram_gb = st.number_input(
                "System RAM GB", min_value=1.0, key="system_ram_gb"
            )

    with right_col:
        st.subheader("Model")
        model_row1_col1, model_row1_col2 = st.columns(2)
        with model_row1_col1:
            model_family = st.selectbox(
                "Model family",
                MODEL_FAMILY_OPTIONS,
                key="model_family",
            )
        with model_row1_col2:
            quantization = st.selectbox(
                "Quantization",
                QUANTIZATION_OPTIONS,
                key="quantization",
            )

        model_row2_col1, model_row2_col2 = st.columns(2)
        with model_row2_col1:
            model_size_b = st.number_input(
                "Model size B", min_value=0.1, key="model_size_b"
            )
        with model_row2_col2:
            active_parameters_b = st.number_input(
                "Active parameters B",
                min_value=0.1,
                key="active_parameters_b",
            )

        is_moe = st.selectbox(
            "Is MoE",
            MOE_OPTIONS,
            key="is_moe",
        )

        st.divider()
        st.subheader("Runtime")
        runtime_col1, runtime_col2 = st.columns(2)
        with runtime_col1:
            backend = st.selectbox(
                "Backend",
                BACKEND_OPTIONS,
                key="backend",
            )
        with runtime_col2:
            workload = st.selectbox(
                "Workload",
                WORKLOAD_OPTIONS,
                key="workload",
            )
        force_prediction = st.checkbox(
            "Show prediction anyway, even if feasibility check fails",
            value=False,
        )

        form_estimated_memory_gb = estimate_model_memory_gb(model_size_b, quantization)
        form_memory_headroom_gb = float(vram_gb) - form_estimated_memory_gb
        form_is_laptop_gpu = bool_from_value(selected_gpu["is_laptop"])
        form_is_feasible = form_estimated_memory_gb <= float(vram_gb)
        form_is_near_vram_limit = (
            form_is_feasible and form_estimated_memory_gb > float(vram_gb) * 0.85
        )
        form_confidence = prediction_confidence(
            gpu_name=training_gpu_key(selected_gpu["gpu_name"]),
            gpu_generation=gpu_generation,
            vram_gb=float(vram_gb),
            model_size_b=float(model_size_b),
            quantization=quantization,
            backend=backend,
            workload=workload,
            is_laptop=form_is_laptop_gpu,
            estimated_memory_gb=form_estimated_memory_gb,
        )

        st.divider()
        st.subheader("Feasibility")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("VRAM", f"{float(vram_gb):.1f} GB")
        m2.metric("Model memory", f"{form_estimated_memory_gb:.1f} GB")
        m3.metric("Headroom", f"{form_memory_headroom_gb:.1f} GB")
        m4.metric("Confidence", form_confidence)
        if not form_is_feasible:
            st.error("Not feasible")
        elif form_is_near_vram_limit:
            st.warning("Near VRAM limit")
        else:
            st.success("Feasible")

    submitted = st.form_submit_button("Predict", use_container_width=True)

estimated_memory_gb = estimate_model_memory_gb(model_size_b, quantization)
memory_headroom_gb = float(vram_gb) - estimated_memory_gb
is_laptop_gpu = bool_from_value(selected_gpu["is_laptop"])
is_feasible = estimated_memory_gb <= float(vram_gb)
is_near_vram_limit = is_feasible and estimated_memory_gb > float(vram_gb) * 0.85
confidence = prediction_confidence(
    gpu_name=training_gpu_key(selected_gpu["gpu_name"]),
    gpu_generation=gpu_generation,
    vram_gb=float(vram_gb),
    model_size_b=float(model_size_b),
    quantization=quantization,
    backend=backend,
    workload=workload,
    is_laptop=is_laptop_gpu,
    estimated_memory_gb=estimated_memory_gb,
)

if submitted:
    st.markdown("## Prediction result")
    relevant_warnings = prediction_warning_messages(
        gpu_generation=gpu_generation,
        vram_gb=float(vram_gb),
        model_size_b=float(model_size_b),
        is_moe=is_moe,
        is_feasible=is_feasible,
        is_near_vram_limit=is_near_vram_limit,
        force_prediction=force_prediction,
    )
    warnings = preset_warning_messages(selected_gpu, selected_model_preset)
    warnings.extend(
        message for message in relevant_warnings if message not in warnings
    )

    if not is_feasible and not force_prediction:
        st.error(
            "This model is unlikely to fit fully in the selected GPU VRAM. Prediction "
            "is not shown."
        )
        st.info("Try a smaller model, stronger quantization, or a GPU with more VRAM.")
    else:
        if force_prediction and not is_feasible:
            st.warning(
                "This prediction may be unreliable because feasibility check failed."
            )

        input_df = pd.DataFrame(
            [
                {
                    "vram_gb": vram_gb,
                    "cuda_cores": cuda_cores,
                    "memory_bus_bits": memory_bus_bits,
                    "memory_bandwidth_gbps": memory_bandwidth_gbps,
                    "tdp_watts": tdp_watts,
                    "model_size_b": model_size_b,
                    "active_parameters_b": active_parameters_b,
                    "cpu_cores": cpu_cores,
                    "system_ram_gb": system_ram_gb,
                    "gpu_generation": gpu_generation,
                    "tensor_cores": tensor_cores,
                    "model_family": model_family,
                    "is_moe": is_moe,
                    "quantization": quantization,
                    "backend": backend,
                    "workload": workload,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        prediction = float(model.predict(input_df)[0])
        prediction = max(prediction, 0.0)

        st.metric("Predicted decode/generation speed", f"{prediction:.2f} tok/s")
        st.write(f"Usability label: {usability_label(prediction)}")
        st.write(f"Prediction confidence: {confidence}")

    with st.expander(
        "Warnings for this prediction",
        expanded=bool(warnings),
    ):
        if warnings:
            st.warning("\n".join(f"- {message}" for message in warnings))
        else:
            st.write("No additional warnings for this prediction.")

with st.expander("Important assumptions and limitations", expanded=False):
    st.write(GENERAL_LIMITATION_TEXT)
    st.write(
        "The estimate does not model CPU offload, partial GPU offload, "
        "context-length scaling, or backend-specific kernels beyond the features "
        "used during training."
    )
