# llm-inference-speed-predictor

Technical project for a regression system that predicts local LLM generation speed on NVIDIA GPUs from GPU specifications, model settings, quantization, and runtime configuration.

## Folder structure

```text
data/raw/                         Raw GPU and benchmark CSV files
data/processed/                   Generated processed dataset
images/                           Generated plots
models/                           Trained model artifact
notebook/                         Technical notebook
src/data_prep.py                  Merge and validate raw CSV data
src/train_model.py                Train and compare regression pipelines
app.py                            Streamlit prediction app
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

```bash
python src/data_prep.py
```

## Model training

Replace `data/raw/benchmark_raw.csv` placeholder examples with verified benchmark data first.

```bash
python src/train_model.py
```

## Streamlit app

```bash
streamlit run app.py
```

## Data note

The target variable is generation tokens per second only. Prompt-processing tokens/sec and total average tokens/sec should not be mixed with generation tokens/sec.

`data/raw/benchmark_raw.csv` contains placeholder example rows only. The placeholder numbers are not real benchmark evidence and must be replaced with verified benchmark data before real training.

Training filters to `measurement_type == "generation"` and excludes rows where `is_placeholder` is true. `source` and `gpu_name` are not used as default training features.
