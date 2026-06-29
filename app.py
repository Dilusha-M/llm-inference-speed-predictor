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


st.title("LLM Inference Speed Predictor")
st.caption("Prediction accuracy depends on dataset quality.")
st.warning(
    "Prediction is for generation/decode speed. Real performance can change with "
    "software version, driver version, thermal limits, prompt length, and context growth."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file is missing. Add verified benchmark data, run data preparation and "
        "training, then create models/final_model.pkl."
    )
    st.stop()

model = load_model()
metadata = load_metadata()

if metadata:
    st.info(
        "Selected model: "
        f"{metadata.get('best_experiment_name', 'unknown experiment')} / "
        f"{metadata.get('best_model_name', 'unknown model')}"
    )

with st.form("prediction_form"):
    gpu_generation = st.selectbox("GPU generation", ["Ampere", "Turing", "Pascal", "Ada"])
    vram_gb = st.number_input("VRAM GB", min_value=1.0, value=12.0, step=1.0)
    cuda_cores = st.number_input("CUDA cores", min_value=1, value=3584, step=128)
    memory_bus_bits = st.number_input("Memory bus bits", min_value=1, value=192, step=32)
    memory_bandwidth_gbps = st.number_input(
        "Memory bandwidth GB/s", min_value=1.0, value=360.0, step=10.0
    )
    tdp_watts = st.number_input("TDP watts", min_value=1.0, value=170.0, step=10.0)
    tensor_cores = st.selectbox("Tensor cores", ["yes", "no"])
    model_family = st.text_input("Model family", value="LLaMA")
    model_size_b = st.number_input(
        "Model size in billions", min_value=0.1, value=7.0, step=0.5
    )
    is_moe = st.selectbox("Mixture of Experts (MoE)", ["no", "yes"])
    active_parameters_b = st.number_input(
        "Active parameters in billions", min_value=0.1, value=7.0, step=0.5
    )
    quantization = st.selectbox("Quantization", ["FP16", "INT8", "Q8", "Q6", "Q5", "Q4"])
    backend = st.selectbox(
        "Backend", ["llama.cpp CUDA", "exllamav2", "transformers", "vLLM"]
    )
    context_length = st.number_input("Context length", min_value=1, value=2048, step=512)
    prompt_tokens = st.number_input("Prompt tokens", min_value=1, value=512, step=128)
    generated_tokens = st.number_input("Generated tokens", min_value=1, value=128, step=32)
    submitted = st.form_submit_button("Predict generation tokens per second")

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
                "is_moe": is_moe,
                "active_parameters_b": active_parameters_b,
                "context_length": context_length,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,
                "gpu_generation": gpu_generation,
                "tensor_cores": tensor_cores,
                "model_family": model_family,
                "quantization": quantization,
                "backend": backend,
            }
        ]
    )
    prediction = float(model.predict(input_data)[0])
    prediction = max(prediction, 0.0)

    st.metric("Predicted generation tokens/sec", f"{prediction:.2f}")
    st.write(f"Usability label: {usability_label(prediction)}")
