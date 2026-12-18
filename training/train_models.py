#!/usr/bin/env python3
"""Train EngineGuard sensor, audio and DEFault models; export browser JSON."""
import io, json, zipfile, hashlib, math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly, get_window
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]  # repository root
MODEL_DIR = ROOT / 'models'; MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR = ROOT / 'results'; RESULTS_DIR.mkdir(exist_ok=True)
SEED = 42
results = {}

def export_forest(clf, feature_names, class_labels, extra):
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        trees.append({
            'feature': [int(x) for x in t.feature],
            'threshold': [round(float(x), 6) for x in t.threshold],
            'left': [int(x) for x in t.children_left],
            'right': [int(x) for x in t.children_right],
            # leaf class counts (only meaningful where left == -1)
            'value': [[round(float(c), 3) for c in row[0]] for row in t.value],
        })
    out = {'feature_names': feature_names, 'class_labels': class_labels,
           'n_trees': len(trees), 'trees': trees}
    out.update(extra)
    return out

def js_predict(model, X):
    """JS-style traversal: average leaf class proportions across trees."""
    n_classes = len(model['class_labels'])
    preds = []
    for row in X:
        scores = np.zeros(n_classes)
        for tree in model['trees']:
            node = 0
            while tree['left'][node] != -1:
                node = tree['left'][node] if row[tree['feature'][node]] <= tree['threshold'][node] else tree['right'][node]
            counts = np.array(tree['value'][node], dtype=float)
            scores += counts / counts.sum()
        preds.append(int(np.argmax(scores)))
    return np.array(preds)

def feature_stats(X, feature_names, healthy_mask=None):
    stats = {}
    for i, name in enumerate(feature_names):
        col = X[:, i]
        s = {'min': float(np.min(col)), 'max': float(np.max(col)),
             'p1': float(np.percentile(col, 1)), 'p5': float(np.percentile(col, 5)),
             'p50': float(np.percentile(col, 50)), 'p95': float(np.percentile(col, 95)),
             'p99': float(np.percentile(col, 99)), 'mean': float(np.mean(col))}
        if healthy_mask is not None:
            s['healthy_median'] = float(np.median(col[healthy_mask]))
            s['healthy_p5'] = float(np.percentile(col[healthy_mask], 5))
            s['healthy_p95'] = float(np.percentile(col[healthy_mask], 95))
        stats[name] = {k: round(v, 6) for k, v in s.items()}
    return stats

# ---------------------------------------------------------------- sensor
print('=== SENSOR ===')
df = pd.read_csv(ROOT / 'data/engine_data.csv')
features = [c for c in df.columns if c != 'Engine Condition']
X = df[features].to_numpy(float); y_raw = df['Engine Condition'].to_numpy(int)
print('shape', df.shape, 'label counts', Counter(y_raw.tolist()))
# Literature: 1 = good (12,317), 0 = bad/defective (7,218). Counts match exactly.
y = (y_raw == 0).astype(int)  # 1 = defective (positive class), 0 = healthy
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
print('train', len(ytr), 'test', len(yte), 'test defective', int(yte.sum()))

def sensor_metrics(clf):
    p = clf.predict(Xte)
    return {'accuracy': float(accuracy_score(yte, p)),
            'balanced_accuracy': float(balanced_accuracy_score(yte, p)),
            'precision_defective': float(precision_score(yte, p, pos_label=1)),
            'recall_defective': float(recall_score(yte, p, pos_label=1)),
            'f1_defective': float(f1_score(yte, p, pos_label=1)),
            'confusion_matrix_rows_true_healthy_defective': confusion_matrix(yte, p).tolist()}

full = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
full.fit(Xtr, ytr); full_m = sensor_metrics(full); print('full', full_m)
compact = RandomForestClassifier(n_estimators=40, max_depth=11, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
compact.fit(Xtr, ytr); comp_m = sensor_metrics(compact); print('compact', comp_m)
imp = {f: float(v) for f, v in zip(features, compact.feature_importances_)}
perm = permutation_importance(compact, Xte, yte, n_repeats=10, random_state=SEED, n_jobs=-1)
perm_imp = {f: float(v) for f, v in zip(features, perm.importances_mean)}
print('importance', imp); print('permutation', perm_imp)

shap_info = None
try:
    import shap
    explainer = shap.TreeExplainer(compact)
    sv = explainer.shap_values(Xte[:500])
    arr = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    shap_info = {f: float(np.mean(np.abs(arr[:, i]))) for i, f in enumerate(features)}
    print('mean |SHAP| (defective class, 500 test rows)', shap_info)
except Exception as e:
    print('SHAP failed:', type(e).__name__, e)

sensor_extra = {
    'model_type': 'RandomForestClassifier (compact browser export)',
    'dataset': 'Automotive Vehicles Engine Health Dataset (Kaggle, parvmodi), engine_data.csv',
    'label_meaning': {'original_1': 'good/healthy (12,317 rows)', 'original_0': 'bad/defective (7,218 rows)',
                      'exported_class_0': 'Healthy', 'exported_class_1': 'Defective'},
    'split': {'train': int(len(ytr)), 'test': int(len(yte)), 'seed': SEED, 'stratified': True},
    'metrics_full_300_trees': full_m, 'metrics_compact_exported': comp_m,
    'feature_importance': imp, 'permutation_importance_test': perm_imp,
    'mean_abs_shap_defective_500_test_rows': shap_info,
    'feature_stats_train': feature_stats(Xtr, features, healthy_mask=(ytr == 0)),
    'compact_config': {'n_estimators': 40, 'max_depth': 11, 'class_weight': 'balanced_subsample'},
}
sensor_model = export_forest(compact, features, ['Healthy', 'Defective'], sensor_extra)
with open(MODEL_DIR / 'sensor_model.json', 'w') as f: json.dump(sensor_model, f)
agree = float(np.mean(js_predict(sensor_model, Xte) == compact.predict(Xte)))
print('sensor JSON traversal agreement with sklearn on test:', agree)
results['sensor'] = {'full': full_m, 'compact': comp_m, 'importance': imp,
                     'permutation': perm_imp, 'shap': shap_info, 'agreement': agree,
                     'counts': {str(k): int(v) for k, v in Counter(y_raw.tolist()).items()}}

# ---------------------------------------------------------------- audio
print('=== AUDIO ===')
SR = 22050; N_FFT = 2048; HOP = 512; N_MEL = 40; N_MFCC = 20

def mel_filterbank(sr, n_fft, n_mel, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2
    def hz2mel(h): return 2595 * np.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2)
    freqs = mel2hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1))
    for i in range(1, n_mel + 1):
        left, centre, right = bins[i - 1], bins[i], bins[i + 1]
        for j in range(left, centre):
            if centre > left: fb[i - 1, j] = (j - left) / (centre - left)
        for j in range(centre, right):
            if right > centre: fb[i - 1, j] = (right - j) / (right - centre)
    return fb

FB = mel_filterbank(SR, N_FFT, N_MEL)

def audio_features(samples, sr):
    x = samples.astype(np.float64)
    if x.ndim > 1: x = x.mean(axis=1)
    x = x / 32768.0 if np.max(np.abs(x)) > 1.5 else x
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    rms = float(np.sqrt(np.mean(x ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    frames = []
    window = get_window('hann', N_FFT)
    for start in range(0, max(1, len(x) - N_FFT + 1), HOP):
        frame = x[start:start + N_FFT]
        if len(frame) < N_FFT: frame = np.pad(frame, (0, N_FFT - len(frame)))
        frames.append(frame * window)
    frames = np.array(frames)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    power = mag ** 2 / N_FFT
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    mel_energy = power @ FB.T
    log_mel = np.log(np.maximum(mel_energy, 1e-10))
    mfcc = dct(log_mel, type=2, axis=1, norm='ortho')[:, :N_MFCC]
    mag_sum = mag.sum(axis=1) + 1e-10
    centroid = (mag @ freqs) / mag_sum
    bandwidth = np.sqrt((mag @ (freqs ** 2)) / mag_sum - centroid ** 2)
    cumsum = np.cumsum(mag, axis=1)
    rolloff = np.array([freqs[np.searchsorted(c, 0.85 * c[-1])] for c in cumsum])
    feats = list(mfcc.mean(axis=0)) + [float(centroid.mean()), float(np.nanmean(bandwidth)),
                                       float(rolloff.mean()), zcr, rms]
    return np.array(feats, dtype=float)

audio_feature_names = [f'mfcc_{i+1}_mean' for i in range(N_MFCC)] + \
    ['spectral_centroid_mean', 'spectral_bandwidth_mean', 'spectral_rolloff85_mean', 'zero_crossing_rate', 'rms']

z = zipfile.ZipFile(ROOT / 'data/car_diagnostics_kaggle.zip')
names = [n for n in z.namelist() if n.lower().endswith('.wav')]
hashes = {}; dup = 0
rows, labels, states = [], [], []
for n in names:
    data = z.read(n)
    h = hashlib.md5(data).hexdigest()
    if h in hashes:
        dup += 1; continue
    hashes[h] = n
    parts = n.split('/')
    state, cls = parts[-3], parts[-2]
    sr, samples = wavfile.read(io.BytesIO(data))
    rows.append(audio_features(samples, sr)); labels.append(cls); states.append(state)
Xa = np.array(rows); print('audio X', Xa.shape, 'duplicates removed', dup)
print('classes', Counter(labels)); print('states', Counter(states))
classes = sorted(set(labels)); y_a = np.array([classes.index(c) for c in labels])
Xatr, Xate, yatr, yate = train_test_split(Xa, y_a, test_size=0.2, random_state=SEED, stratify=y_a)

def audio_metrics(clf):
    p = clf.predict(Xate)
    return {'accuracy': float(accuracy_score(yate, p)),
            'balanced_accuracy': float(balanced_accuracy_score(yate, p)),
            'macro_f1': float(f1_score(yate, p, average='macro')),
            'per_class': classification_report(yate, p, target_names=classes, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(yate, p).tolist()}

afull = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
afull.fit(Xatr, yatr); afull_m = audio_metrics(afull)
print('audio full acc', afull_m['accuracy'], 'macroF1', afull_m['macro_f1'])
acompact = RandomForestClassifier(n_estimators=60, max_depth=11, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
acompact.fit(Xatr, yatr); acomp_m = audio_metrics(acompact)
print('audio compact acc', acomp_m['accuracy'], 'macroF1', acomp_m['macro_f1'])
print(classification_report(yate, acompact.predict(Xate), target_names=classes, zero_division=0))
a_imp = {f: float(v) for f, v in zip(audio_feature_names, acompact.feature_importances_)}
normal_mask = np.array([c.startswith('normal') for c in labels])
# healthy mask aligned to train split: recompute via indices
idx = np.arange(len(labels))
_, _, idx_tr, _ = train_test_split(idx, y_a, test_size=0.2, random_state=SEED, stratify=y_a)
audio_extra = {
    'model_type': 'RandomForestClassifier (compact browser export)',
    'dataset': 'Car Diagnostics Dataset (Kaggle, malakragaie), 1,386 WAVs',
    'class_counts': dict(Counter(labels)), 'state_counts': dict(Counter(states)),
    'exact_duplicate_files_removed': int(dup),
    'feature_extraction': {'sample_rate': SR, 'n_fft': N_FFT, 'hop': HOP, 'window': 'hann',
                           'pre_emphasis': 0.97, 'n_mel_filters': N_MEL, 'n_mfcc': N_MFCC,
                           'mfcc_aggregation': 'mean over frames',
                           'extra_features': 'spectral centroid/bandwidth/rolloff85 means, ZCR, RMS (pre-emphasis signal for spectral, raw for ZCR/RMS)'},
    'split': {'train': int(len(yatr)), 'test': int(len(yate)), 'seed': SEED, 'stratified': True},
    'metrics_full_300_trees': afull_m, 'metrics_compact_exported': acomp_m,
    'feature_importance': a_imp,
    'feature_stats_train': feature_stats(Xatr, audio_feature_names, healthy_mask=normal_mask[idx_tr]),
    'compact_config': {'n_estimators': 60, 'max_depth': 11, 'class_weight': 'balanced_subsample'},
}
audio_model = export_forest(acompact, audio_feature_names, classes, audio_extra)
with open(MODEL_DIR / 'audio_model.json', 'w') as f: json.dump(audio_model, f)
a_agree = float(np.mean(js_predict(audio_model, Xate) == acompact.predict(Xate)))
print('audio JSON traversal agreement:', a_agree)
results['audio'] = {'full': {k: afull_m[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
                    'compact': {k: acomp_m[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
                    'per_class_compact': acomp_m['per_class'], 'confusion_compact': acomp_m['confusion_matrix'],
                    'classes': classes, 'counts': dict(Counter(labels)), 'states': dict(Counter(states)),
                    'duplicates_removed': int(dup), 'agreement': a_agree, 'importance': a_imp}

# ---------------------------------------------------------------- DEFault
print('=== DEFAULT ===')
try:
    from matio import load_from_mat
    ddf = load_from_mat(str(ROOT / 'data/Features_2500RPM_60dB_full.mat'))['DataBase_table']
    sev_cols = list(ddf.columns[84:]); feat_cols = list(ddf.columns[:84])
    sev = ddf[sev_cols]
    def label_row(r):
        if r.max() < 1: return 'Normal'
        if r['DP'] >= 1: return 'Intake manifold pressure reduction'
        if any(r[f'fcomp{i}'] >= 1 for i in range(1, 7)): return 'Compression ratio reduction'
        return 'Fuel injection reduction'
    y_d_labels = sev.apply(label_row, axis=1)
    print('DEFault shape', ddf.shape, Counter(y_d_labels.tolist()))
    dclasses = ['Normal', 'Intake manifold pressure reduction', 'Compression ratio reduction', 'Fuel injection reduction']
    y_d = np.array([dclasses.index(c) for c in y_d_labels])
    X_d = ddf[feat_cols].to_numpy(float)
    Xdtr, Xdte, ydtr, ydte = train_test_split(X_d, y_d, test_size=0.2, random_state=SEED, stratify=y_d)
    def d_metrics(clf, X_, y_):
        p = clf.predict(X_)
        return {'accuracy': float(accuracy_score(y_, p)),
                'balanced_accuracy': float(balanced_accuracy_score(y_, p)),
                'macro_f1': float(f1_score(y_, p, average='macro')),
                'per_class': classification_report(y_, p, target_names=dclasses, output_dict=True, zero_division=0),
                'confusion_matrix': confusion_matrix(y_, p).tolist()}
    dfull = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
    dfull.fit(Xdtr, ydtr); dfull_m = d_metrics(dfull, Xdte, ydte)
    print('DEFault full acc', dfull_m['accuracy'], 'macroF1', dfull_m['macro_f1'])
    dcompact = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=SEED, n_jobs=-1, class_weight='balanced_subsample')
    dcompact.fit(Xdtr, ydtr); dcomp_m = d_metrics(dcompact, Xdte, ydte)
    print('DEFault compact acc', dcomp_m['accuracy'], 'macroF1', dcomp_m['macro_f1'])
    # cross-noise check: compact model on 0dB file (noisiest)
    ddf0 = load_from_mat(str(ROOT / 'data/Features_2500RPM_0dB_full.mat'))['DataBase_table']
    X0 = ddf0[feat_cols].to_numpy(float)
    cross = d_metrics(dcompact, X0, y_d)
    print('DEFault compact on 0dB all rows acc', cross['accuracy'])
    d_imp = {f: float(v) for f, v in zip(feat_cols, dcompact.feature_importances_)}
    top_imp = dict(sorted(d_imp.items(), key=lambda kv: -kv[1])[:15])
    d_extra = {
        'model_type': 'RandomForestClassifier (compact browser export)',
        'dataset': 'Diesel Engine Faults Features Dataset (3500-DEFault), Mendeley DOI 10.17632/k22zxz29kr.1, Features_2500RPM_60dB_full.mat (60dB SNR = cleanest; 0dB = noisiest)',
        'label_derivation': 'From 13 severity columns (DP, fcomp1-6, fcomb1-6): max severity <1 -> Normal (250); DP>=1 -> Intake manifold pressure reduction (250); any fcomp>=1 -> Compression ratio reduction (1500); any fcomb>=1 -> Fuel injection reduction (1500). Counts match dataset documentation exactly.',
        'class_counts': dict(Counter(y_d_labels.tolist())),
        'split': {'train': int(len(ydtr)), 'test': int(len(ydte)), 'seed': SEED, 'stratified': True},
        'metrics_full_300_trees': dfull_m, 'metrics_compact_exported': dcomp_m,
        'cross_noise_compact_on_0db_all_3500_rows': {k: cross[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
        'feature_importance': d_imp,
        'feature_stats_train': feature_stats(Xdtr, feat_cols, healthy_mask=(ydtr == 0)),
        'compact_config': {'n_estimators': 50, 'max_depth': 10, 'class_weight': 'balanced_subsample'},
        'note': '84 features: Mp_1-6, mu_1-6 (cylinder pressure mean/max), F/A/P_k1-24 torsional vibration spectral frequency/amplitude/phase. Fixed 2500 RPM simulated data.',
    }
    d_model = export_forest(dcompact, feat_cols, dclasses, d_extra)
    with open(MODEL_DIR / 'default_model.json', 'w') as f: json.dump(d_model, f)
    d_agree = float(np.mean(js_predict(d_model, Xdte) == dcompact.predict(Xdte)))
    print('DEFault JSON traversal agreement:', d_agree)
    results['default'] = {'full': {k: dfull_m[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
                          'compact': {k: dcomp_m[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
                          'per_class_compact': dcomp_m['per_class'], 'confusion_compact': dcomp_m['confusion_matrix'],
                          'cross_0db': {k: cross[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')},
                          'counts': dict(Counter(y_d_labels.tolist())), 'agreement': d_agree,
                          'top_importance': top_imp}
except Exception as e:
    import traceback; traceback.print_exc()
    results['default'] = {'error': f'{type(e).__name__}: {e}'}

with open(RESULTS_DIR / 'training_results.json', 'w') as f: json.dump(results, f, indent=2)
for p in sorted(MODEL_DIR.iterdir()):
    print(p.name, p.stat().st_size)
print('DONE')
