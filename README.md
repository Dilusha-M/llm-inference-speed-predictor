# llm-inference-speed-predictor

Technical project for a regression system that predicts local LLM generation speed on NVIDIA GPUs from GPU specifications, model settings, quantization, and runtime configuration.

## Folder structure

```text
data/raw/                         Raw GPU and benchmark CSV files
data/presets/                     GPU and model preset CSV files for the app
data/processed/                   Generated processed dataset
images/                           Generated plots
models/                           Trained model artifact
notebook/                         Technical notebook
src/import_llm_speed_benchmarks.py Import LLM-speed NVIDIA runs.csv data
src/build_combined_dataset.py      Build combined NVIDIA decode-speed dataset
src/data_prep.py                  Merge and validate raw CSV data
src/validate_presets.py           Validate app preset CSV files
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

Place the LLM-speed `runs.csv` file at:

```text
data/raw/llm_speed_runs.csv
```

Import the existing controlled XiongjieDai dataset:

```bash
python src/import_xiongjiedai_benchmarks.py
python src/data_prep.py
```

Import LLM-speed NVIDIA rows:

```bash
python src/import_llm_speed_benchmarks.py
```

Build the combined NVIDIA decode dataset:

```bash
python src/build_combined_dataset.py
```

## Model training

```bash
python src/train_model.py --dataset controlled_xiongjiedai
python src/train_model.py --dataset llm_speed_nvidia
python src/train_model.py --dataset combined_nvidia
```

`combined_nvidia` is the default dataset mode. Backward-compatible aliases `old`, `llm_speed`, and `combined` are still accepted.

## Streamlit app

```bash
python src/validate_presets.py
python src/train_model.py --dataset combined_nvidia
streamlit run app.py
```

GPU presets are convenience inputs only. Users can adjust all hardware values after selecting a preset.

Predictions for GPUs not represented in training data should be interpreted cautiously.

## Data note

The target variable is decode/generation tokens per second only. Prompt-processing tokens/sec and total average tokens/sec should not be mixed with generation tokens/sec.

`data/raw/benchmark_raw.csv` contains placeholder example rows only. The placeholder numbers are not real benchmark evidence and must be replaced with verified benchmark data before real training.

Training filters to `measurement_type == "generation"` and excludes rows where `is_placeholder` is true. `source` and `gpu_name` are not used as default training features.
