# EngineGuard

Multi-modal machine learning framework for engine fault diagnosis with SHAP-based explainability and automated diagnostic reporting.

Final-year project by **Mujahith Ahamed J** and **Sri Krithick Raja K**, B.Tech Artificial Intelligence and Data Science, B. S. Abdur Rahman Crescent Institute of Science and Technology.

EngineGuard combines three real Random Forest models that run in the browser in the demo app:

1. **Sensor diagnosis** — Healthy / Defective from six engine sensor readings.
2. **Batch CSV analysis** — auto-detects the 6-column sensor format or the 84-column DEFault format and classifies every row.
3. **Sound analysis** — engine-condition classification from an uploaded recording using MFCC and spectral features.

## Models and honest metrics

All splits are stratified 80/20 with seed 42. Metrics below are for the exported compact models in `models/`, measured on held-out test data. Full detail: [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md) and [results/training_results.json](results/training_results.json).

### 1. Sensor model — `models/sensor_model.json`

- Dataset: [Automotive Vehicles Engine Health](https://www.kaggle.com/datasets/parvmodi/automotive-vehicles-engine-health) (Kaggle, parvmodi) — 19,535 records, 6 features: engine RPM, lubricating oil pressure, fuel pressure, coolant pressure, lubricating oil temperature, coolant temperature.
- Model: Random Forest, 40 trees, max depth 11, class-weighted.
- Held-out accuracy **65.2%**, balanced accuracy 65.0%, defective recall **64.0%**, defective precision 52.4%.
- SHAP (TreeExplainer) ranks **engine RPM** as the most influential feature.
- Limitation: binary Healthy/Defective only — it does not name a fault type, and ~65% is the real signal in this dataset, not high-accuracy diagnosis.

### 2. Audio model — `models/audio_model.json`

- Dataset: [Car Diagnostics Dataset](https://www.kaggle.com/datasets/malakragaie/car-diagnostics-dataset) (Kaggle, malakragaie) — 1,386 WAV recordings, 13 classes across idle, startup, braking and combined-fault states.
- Features: 25 per recording — 20 MFCC means plus spectral centroid, bandwidth, rolloff, zero-crossing rate and RMS.
- Model: Random Forest, 60 trees, max depth 11.
- Held-out accuracy **65.1%**, balanced accuracy 62.6%, macro-F1 0.628. Normal idle, power steering, dead battery and bad ignition are the strongest classes; combined-fault classes are the weak spot.

### 3. DEFault diesel fault-type model — `models/default_model.json`

- Dataset: [Diesel Engine Faults Features Dataset (3500-DEFault)](https://data.mendeley.com/datasets/k22zxz29kr/1), Mendeley, DOI 10.17632/k22zxz29kr.1 — 3,500 samples, 84 features at a fixed 2,500 RPM. Classes: Normal, intake manifold pressure reduction, compression ratio reduction, fuel injection reduction.
- Model: Random Forest, 50 trees, max depth 10, trained on the 60 dB SNR file (the cleanest; in this dataset dB is signal-to-noise ratio, so 0 dB is the noisiest).
- It scores 100% on held-out clean 60 dB simulated data, but only **12.2%** on the noisy 0 dB file. That 100% is clean simulated-data separability — it is **not** real-world accuracy and is never claimed as such.

## How reports are generated

In the demo app, after a diagnosis the browser builds a clean one-page PDF report from the actual result — nothing is pre-written or hardcoded:

- the prediction (Healthy/Defective, or the sound class) with its probability and a Low / Borderline / High risk level;
- the input readings (or recording details) that produced it;
- the top contributing factors for that specific input, with a plain-English explanation;
- recommended next checks;
- the model's honest held-out metrics and limitations, so the report never overstates confidence.

The same result can also be copied as a text summary, batch results download as CSV, and session history can be reopened or exported. History is session-only and resets on refresh.

## Repository structure

```
EngineGuard/
├── README.md
├── training/
│   ├── train_models.py      # trains all three models, exports browser JSON
│   └── requirements.txt
├── models/
│   ├── sensor_model.json    # compact Random Forest (browser traversal format)
│   ├── audio_model.json
│   └── default_model.json
├── results/
│   └── training_results.json
├── docs/
│   └── MODEL_REPORT.md      # full metrics, confusion matrices, limitations
└── sample-data/
    ├── sensor-sample.csv            # 12 real rows to try batch upload
    └── sensor-sample-answer-key.txt # true labels (some mismatches expected at 65.2%)
```

Model JSON format: `feature_names`, `class_labels`, `n_trees`, and `trees[]` with `feature`, `threshold`, `left`, `right`, `value` (leaf class counts). Prediction averages leaf class proportions across trees and takes the argmax — the same traversal the browser demo uses, verified against scikit-learn (99.97–100% agreement on test sets).

## Retraining

Raw datasets are not committed to this repository (size and dataset licences). Download them from the source links above and place them in a local `data/` folder at the repository root:

```
data/engine_data.csv                        # Automotive Vehicles Engine Health
data/car_diagnostics_kaggle.zip             # Car Diagnostics Dataset
data/Features_2500RPM_60dB_full.mat         # DEFault, cleanest file
data/Features_2500RPM_0dB_full.mat          # DEFault, noisiest file (cross-noise check)
```

Then:

```bash
pip install -r training/requirements.txt
python training/train_models.py
```

This retrains all three models with the same seed and splits, re-exports `models/*.json`, and rewrites `results/training_results.json`.

## Demo status

The interactive demo runs the three exported models in the browser: single sensor diagnosis with presets, batch CSV for both formats with sample downloads, sound analysis with sample recordings, history, and PDF reports. It is a demonstration built on public datasets with the honest metrics above — not a certified diagnostic tool.
