# EngineGuard — Model Report

Trained 16 Dec 2026. Script: `~/workspace/engineguard/train_models.py` (venv: scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, shap 0.54.1, mat-io for MATLAB tables). All splits stratified 80/20, seed 42. Exported browser models are compact Random Forests; UI should quote the **compact** metrics.

## 1. Sensor model — `model/sensor_model.json` (1683266 bytes)

- Dataset: Automotive Vehicles Engine Health (Kaggle parvmodi), `data/engine_data.csv`, 19,535 rows, 6 features: Engine rpm, Lub oil pressure, Fuel pressure, Coolant pressure, lub oil temp, Coolant temp. No missing values, no duplicate rows.
- Label meaning verified by counts: original `Engine Condition` 1 = good/healthy (12,317 rows, 63.05%), 0 = bad/defective (7,218 rows, 36.95%) — exactly the literature counts. Exported classes: 0=Healthy, 1=Defective.
- Split: train 15,628 / test 3,907 (1,444 defective in test).
- Full RF (300 trees): accuracy 65.73%, balanced accuracy 59.31%, defective precision 0.5585, recall 0.3470, F1 0.4280. Confusion (rows true Healthy/Defective): [[2067, 396], [943, 501]].
- **Exported compact RF (40 trees, max_depth 11, class_weight balanced_subsample): accuracy 65.22%, balanced accuracy 64.96%, defective precision 0.5241, recall 0.6399, F1 0.5762. Confusion: [[1624, 839], [520, 924]].** (Compact beats full on balanced accuracy/recall — depth limit + class weighting.)
- Feature importance (compact): Engine rpm 0.348, Lub oil pressure 0.128, Fuel pressure 0.157, Coolant pressure 0.110, lub oil temp 0.145, Coolant temp 0.113.
- Permutation importance (test, accuracy drop): Engine rpm 0.0990, Lub oil pressure 0.0165, Fuel pressure 0.0227, Coolant pressure 0.0093, lub oil temp 0.0162, Coolant temp 0.0069.
- Mean |SHAP| for Defective class (TreeExplainer, 500 test rows): Engine rpm 0.1159, Lub oil pressure 0.0307, Fuel pressure 0.0470, Coolant pressure 0.0126, lub oil temp 0.0453, Coolant temp 0.0156.
- JSON traversal agreement with sklearn on test set: 99.97% (thresholds rounded to 6 dp in export).
- Limitation: binary healthy/defective only — no fault type. Modest accuracy (~65%) is the real signal in this dataset; do not present as high-accuracy diagnosis.

## 2. Audio model — `model/audio_model.json` (2341069 bytes)

- Dataset: Car Diagnostics Dataset (Kaggle malakragaie), `data/car_diagnostics_kaggle.zip`, 1,386 WAVs, 13 classes. States: {'braking state': 153, 'combined': 437, 'idle state': 616, 'startup state': 180}.
- Class counts: {'normal_brakes': 77, 'worn_out_brakes': 76, 'no oil_serpentine belt': 107, 'power steering combined_no oil': 107, 'power steering combined_no oil_serpentine belt': 107, 'power steering combined_serpentine belt': 116, 'low_oil': 107, 'normal_engine_idle': 264, 'power_steering': 129, 'serpentine_belt': 116, 'bad_ignition': 62, 'dead_battery': 57, 'normal_engine_startup': 61}.
- Exact-duplicate check (MD5): 0 duplicate files — all 1,386 hashes unique, no cross-class duplicates, so no dedup needed before split.
- Features (25): 20 MFCC means (manual MFCC: resample 22,050 Hz, pre-emphasis 0.97, frame 2048/hop 512 Hann, 40 mel filters, log, DCT-II ortho) + spectral centroid/bandwidth/rolloff85 means + ZCR + RMS. Exact parameters stored in JSON `feature_extraction` — browser must replicate them.
- Split: train 1,108 / test 278.
- Full RF (300 trees): accuracy 66.91%, balanced accuracy 64.97%, macro-F1 0.6526.
- **Exported compact RF (60 trees, max_depth 11): accuracy 65.11%, balanced accuracy 62.56%, macro-F1 0.6279.**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| bad_ignition | 1.000 | 0.667 | 0.800 | 12 |
| dead_battery | 1.000 | 0.727 | 0.842 | 11 |
| low_oil | 0.625 | 0.455 | 0.526 | 22 |
| no oil_serpentine belt | 0.471 | 0.364 | 0.410 | 22 |
| normal_brakes | 0.450 | 0.600 | 0.514 | 15 |
| normal_engine_idle | 0.877 | 0.943 | 0.909 | 53 |
| normal_engine_startup | 0.556 | 0.833 | 0.667 | 12 |
| power steering combined_no oil | 0.364 | 0.364 | 0.364 | 22 |
| power steering combined_no oil_serpentine belt | 0.481 | 0.591 | 0.531 | 22 |
| power steering combined_serpentine belt | 0.350 | 0.304 | 0.326 | 23 |
| power_steering | 0.800 | 0.923 | 0.857 | 26 |
| serpentine_belt | 0.762 | 0.696 | 0.727 | 23 |
| worn_out_brakes | 0.714 | 0.667 | 0.690 | 15 |

- Confusion matrix (rows true, order = class list above): [[8, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0], [0, 8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2], [0, 0, 10, 1, 4, 1, 2, 4, 0, 0, 0, 0, 0], [0, 0, 2, 8, 0, 0, 0, 1, 3, 5, 0, 3, 0], [0, 0, 0, 0, 9, 5, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 50, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 10, 0, 0, 0, 0, 0, 0], [0, 0, 4, 4, 1, 0, 0, 8, 3, 0, 2, 0, 0], [0, 0, 0, 1, 0, 0, 1, 3, 13, 3, 1, 0, 0], [0, 0, 0, 3, 0, 0, 0, 4, 7, 7, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 24, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0, 0, 4, 1, 16, 1], [0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 1, 10]]
- JSON traversal agreement with sklearn on test set: 100.00%.
- Limitation: combined-fault classes (power steering + no oil / serpentine belt combos) are the weak spot (F1 0.33–0.53); normal idle, power_steering, dead_battery, bad_ignition are strong (F1 0.80–0.91). Small test supports (11–53/class).

## 3. DEFault diesel fault-type model — `model/default_model.json` (109376 bytes)

- Dataset: Diesel Engine Faults Features Dataset (3500-DEFault), Mendeley DOI 10.17632/k22zxz29kr.1. Downloaded via Mendeley public API file list + dataset file URL; SHA256 verified against API for both files. Files saved: `data/Features_2500RPM_60dB_full.mat` (1,547,206 bytes) and `data/Features_2500RPM_0dB_full.mat` (1,616,728 bytes). MATLAB table decoded with mat-io: 3,500 × 97 (84 features + 13 severity columns).
- **Noise-level correction: dB here is SNR — 60dB is the cleanest file, 0dB the noisiest.** Model trained on 60dB.
- Labels derived defensibly from the 13 severity columns (DP, fcomp1–6, fcomb1–6), not guessed: max severity <1 → Normal (250, severities ≤0.1); DP ≥1 → Intake manifold pressure reduction (250); any fcomp ≥1 → Compression ratio reduction (1,500); any fcomb ≥1 → Fuel injection reduction (1,500). Counts match dataset documentation exactly.
- Features (84): Mp_1–6, mu_1–6 (cylinder pressure max/mean), F_k1–24, A_k1–24, P_k1–24 (torsional-vibration spectral frequency/amplitude/phase). Fixed 2,500 RPM, simulated thermodynamic model.
- Split: train 2,800 / test 700.
- Full RF (300 trees): accuracy 100.00%, macro-F1 1.0000.
- **Exported compact RF (50 trees, max_depth 10): accuracy 100.00%, balanced accuracy 100.00%, macro-F1 1.0000. Confusion: [[50, 0, 0, 0], [0, 50, 0, 0], [0, 0, 300, 0], [0, 0, 0, 300]].**
- **Cross-noise warning: the same compact model scored on all 3,500 rows of the 0dB (noisiest) file gets only 12.23% accuracy** — the 100% is clean simulated-data separability at 60dB SNR and does not transfer across noise levels. UI must not claim 100% real-world accuracy; label as trained on clean simulated DEFault data.
- Top feature importances: Mp_1 0.073, A_k2 0.073, Mp_3 0.057, mu_6 0.052, Mp_5 0.052, P_k18 0.046, Mp_6 0.045, A_k21 0.044, mu_4 0.035, A_k12 0.034.
- JSON traversal agreement with sklearn on test set: 100.00%.

## Export format (all three JSONs)

`feature_names`, `class_labels`, `n_trees`, `trees[]` each with `feature`, `threshold`, `left`, `right`, `value` (leaf class counts; leaf where left=-1). Prediction = average leaf class proportions across trees, argmax. Plus dataset/label notes, split, full+compact metrics, feature importance, and `feature_stats_train` (min/max/percentiles/mean + healthy median/p5/p95 per feature) for UI ranges and explanation baselines.

## Files

- `~/workspace/engineguard/model/audio_model.json` — 2341069 bytes
- `~/workspace/engineguard/model/default_model.json` — 109376 bytes
- `~/workspace/engineguard/model/sensor_model.json` — 1683266 bytes
- `~/workspace/engineguard/model/training_results.json` — 11426 bytes
- `~/workspace/engineguard/train_models.py` — full reproducible training/export script
- `~/workspace/engineguard/data/Features_2500RPM_60dB_full.mat`, `~/workspace/engineguard/data/Features_2500RPM_0dB_full.mat` — DEFault downloads (SHA256 verified)
