from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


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


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


st.title("LLM Decode Speed Predictor")
st.caption("NVIDIA GPU benchmark-style decode/generation speed estimate.")
st.warning(
    "Prediction estimates benchmark-style decode/generation speed for NVIDIA GPU "
    "systems. Real speed can vary due to driver version, CUDA version, backend "
    "version, prompt length, context length, thermal limits, and benchmark methodology."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file is missing. Import data, build the combined dataset, and run "
        "training to create models/final_model.pkl."
    )
    st.stop()

model = load_model()
metadata = load_metadata()

if metadata:
    st.info(
        "Selected model: "
        f"{metadata.get('selected_model_name', 'unknown model')} / "
        f"{metadata.get('selected_split_type', 'unknown split')} / "
        f"{metadata.get('dataset_mode', 'unknown dataset')}"
    )

with st.form("prediction_form"):
    gpu_generation = st.selectbox(
        "GPU generation", ["Blackwell", "Ada", "Ampere", "Turing", "Pascal"]
    )
    vram_gb = st.number_input("VRAM GB", min_value=1.0, value=24.0, step=1.0)
    cuda_cores = st.number_input("CUDA cores", min_value=1, value=16384, step=128)
    memory_bus_bits = st.number_input("Memory bus bits", min_value=1, value=384, step=32)
    memory_bandwidth_gbps = st.number_input(
        "Memory bandwidth GB/s", min_value=1.0, value=1008.0, step=10.0
    )
    tdp_watts = st.number_input("TDP watts", min_value=1.0, value=450.0, step=10.0)
    tensor_cores = st.selectbox("Tensor cores", ["yes", "no"])
    cpu_cores = st.number_input("CPU cores", min_value=1.0, value=24.0, step=1.0)
    system_ram_gb = st.number_input("System RAM GB", min_value=1.0, value=128.0, step=1.0)
    model_family = st.selectbox(
        "Model family",
        [
            "LLaMA",
            "Qwen",
            "Gemma",
            "DeepSeek",
            "Phi",
            "Mistral/Codestral",
            "Yi",
            "StableCode",
            "Other",
        ],
    )
    model_size_b = st.number_input("Model size B", min_value=0.1, value=8.0, step=0.5)
    active_parameters_b = st.number_input(
        "Active parameters B", min_value=0.1, value=8.0, step=0.5
    )
    is_moe = st.selectbox("Is MoE", ["no", "yes"])
    quantization = st.selectbox(
        "Quantization", ["unknown", "Q4_K_M", "Q4/4bit", "Q8", "F16"]
    )
    backend = st.selectbox("Backend", ["llama.cpp", "llama.cpp CUDA", "ollama", "vLLM"])
    workload = st.selectbox(
        "Workload",
        [
            "chat-short",
            "chat-long",
            "agent-trace",
            "concurrent-decode",
            "llama-bench-generation",
        ],
    )
    submitted = st.form_submit_button("Predict decode/generation tokens per second")

if submitted:
    input_data = pd.DataFrame(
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
        ]
    )
    prediction = float(model.predict(input_data)[0])
    prediction = max(prediction, 0.0)

    st.metric("Predicted decode/generation tokens/sec", f"{prediction:.2f}")
    st.write(f"Usability label: {usability_label(prediction)}")
