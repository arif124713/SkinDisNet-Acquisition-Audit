#!/usr/bin/env python3
"""Analyze revision experiment predictions once kernels complete.

Reads results/<kernel>/out/<condition>/predictions_*.csv (downloaded kernel
outputs). Computes pooled OOF repeat-averaged macro-F1 per condition and paired
patient-cluster bootstrap CIs (Phase 10 construction, 2,000 reps) for contrasts.
Bootstrap seeds: matched 20271001, EfficientNet 20271002 (fixed in code).
Usage: python analyze_revision.py [--workspace DIR] [--results DIR] [--merged CSV]
"""
import argparse, json, os
from pathlib import Path
_ap = argparse.ArgumentParser(description='Analyze revision experiment predictions (pooled OOF macro-F1, paired patient-cluster bootstrap).')
_ap.add_argument('--workspace', default=os.environ.get('SKINDISNET_WORKSPACE', '.'),
                 help='research workspace root (default: $SKINDISNET_WORKSPACE or .)')
_ap.add_argument('--results', default=None, help='results dir (default: <workspace>/revision_rineng/results)')
_ap.add_argument('--merged', default=None, help='validated_merged_dataset.csv path (default: <workspace>/phase3_dataset_audit/validated_merged_dataset.csv)')
_args = _ap.parse_args()
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

BASE = Path(_args.workspace)
RES = Path(_args.results) if _args.results else BASE / 'revision_rineng' / 'results'
CLASSES = ['Atopic Dermatitis', 'Contact Dermatitis', 'Eczema', 'Scabies',
           'Seborrheic Dermatitis', 'Tinea Corporis']
DEVICES = ['SM-A505F', 'realme C25s', 'iPhone 14 Pro Max']
merged = pd.read_csv(_args.merged or BASE / 'phase3_dataset_audit' / 'validated_merged_dataset.csv')
diag_of = dict(zip(merged.Image_id, merged.Diagnosis))
patients = sorted(merged.Patient_id.unique())
p2i = {p: i for i, p in enumerate(patients)}
NBOOT = 2000

def load_condition(cond, classes=CLASSES):
    """Return {rep: DataFrame with true_idx, pred_idx, patient_idx} pooled OOF."""
    files = sorted(RES.glob(f'*/out/{cond}/predictions_{cond}_r*_f*.csv')) or \
            sorted(RES.glob(f'**/predictions_{cond}_r*_f*.csv'))
    assert len(files) == 25, f'{cond}: expected 25 prediction files, found {len(files)}'
    pooled = {}
    for rep in range(1, 6):
        frames = [pd.read_csv(f) for f in files if f'_r{rep}_' in f.name]
        d = pd.concat(frames, ignore_index=True)
        assert len(d) == 1710 and d.Image_id.is_unique, f'{cond} r{rep} coverage'
        d['true_idx'] = d.Image_id.map(diag_of).map({c: i for i, c in enumerate(classes)})
        d['pred_idx'] = d[[f'prob_{c}' for c in classes]].values.argmax(1)
        d['patient_idx'] = d.Patient_id.map(p2i)
        pooled[rep] = d
    return pooled

def macro_f1_from_cm(cm):
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(len(tp)), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(len(tp)), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(tp)),
                   where=(prec + rec) > 0)
    return float(f1.mean()), prec, rec, f1

def w_macro_f1(d, w, n=6):
    cm = np.zeros((n, n))
    np.add.at(cm, (d.true_idx.values, d.pred_idx.values), w)
    return macro_f1_from_cm(cm)[0]

def point_estimate(pooled):
    per_rep = []
    for rep, d in pooled.items():
        cm = confusion_matrix(d.true_idx, d.pred_idx, labels=range(6)).astype(float)
        per_rep.append(macro_f1_from_cm(cm)[0])
    return float(np.mean(per_rep)), per_rep

def paired_bootstrap(pooled_a, pooled_b, seed):
    """Contrast B - A, paired patient-cluster, predictions fixed, repeat-averaged."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('a', 'b', 'delta')}
    for _ in range(NBOOT):
        sample = rng.choice(416, size=416, replace=True)
        mult = np.bincount(sample, minlength=416).astype(float)
        va = np.mean([w_macro_f1(d, mult[d.patient_idx.values]) for d in pooled_a.values()])
        vb = np.mean([w_macro_f1(d, mult[d.patient_idx.values]) for d in pooled_b.values()])
        out['a'].append(va); out['b'].append(vb); out['delta'].append(vb - va)
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {k: pct(v) for k, v in out.items()}

summary = {}
conds = {}
for cond in ['matchedA', 'matchedB', 'matchedB_seed2', 'effnet_E2A', 'effnet_E2B']:
    try:
        conds[cond] = load_condition(cond)
        mean, per_rep = point_estimate(conds[cond])
        summary[cond] = {'macro_f1_mean': mean, 'per_repeat': per_rep}
        print(cond, round(mean, 4), [round(x, 3) for x in per_rep])
    except AssertionError as e:
        print('SKIP', e)

if 'matchedA' in conds and 'matchedB' in conds:
    ci = paired_bootstrap(conds['matchedA'], conds['matchedB'], seed=20271001)
    summary['matched_contrast'] = {
        'estimate': summary['matchedB']['macro_f1_mean'] - summary['matchedA']['macro_f1_mean'],
        'ci95': ci['delta'], 'matchedA_ci95': ci['a'], 'matchedB_ci95': ci['b']}
    print('matched contrast', round(summary['matched_contrast']['estimate'], 4), ci['delta'])
if 'matchedB' in conds and 'matchedB_seed2' in conds:
    summary['matchedB_seed_sensitivity'] = {
        'seed1': summary['matchedB']['macro_f1_mean'],
        'seed2': summary['matchedB_seed2']['macro_f1_mean']}
if 'effnet_E2A' in conds and 'effnet_E2B' in conds:
    ci = paired_bootstrap(conds['effnet_E2A'], conds['effnet_E2B'], seed=20271002)
    summary['effnet_contrast'] = {
        'estimate': summary['effnet_E2B']['macro_f1_mean'] - summary['effnet_E2A']['macro_f1_mean'],
        'ci95': ci['delta'], 'effnet_E2A_ci95': ci['a'], 'effnet_E2B_ci95': ci['b']}
    print('effnet contrast', round(summary['effnet_contrast']['estimate'], 4), ci['delta'])

# class-wise + confusion for new conditions
for cond, pooled in conds.items():
    cms, prfs = [], []
    for rep, d in pooled.items():
        cms.append(confusion_matrix(d.true_idx, d.pred_idx, labels=range(6)).astype(float))
        prfs.append(precision_recall_fscore_support(
            d.true_idx, d.pred_idx, labels=range(6), zero_division=0))
    cms = np.array(cms)
    mean_rn = (cms / cms.sum(axis=2, keepdims=True)).mean(0)
    pd.DataFrame([{'condition': cond, 'true_class': CLASSES[i],
                   'predicted_class': CLASSES[j], 'mean_row_normalized': mean_rn[i, j],
                   'pooled_count_5_repeats': int(cms[:, i, j].sum())}
                  for i in range(6) for j in range(6)]).to_csv(
        RES / f'confusion_{cond}.csv', index=False)
    P = np.array([x[0] for x in prfs]); R = np.array([x[1] for x in prfs])
    F = np.array([x[2] for x in prfs])
    pd.DataFrame({'condition': cond, 'class': CLASSES, 'precision_mean': P.mean(0),
                  'recall_mean': R.mean(0), 'f1_mean': F.mean(0),
                  'support_images': prfs[0][3]}).to_csv(
        RES / f'classwise_{cond}.csv', index=False)

# device prediction
dev_files = sorted(RES.glob('**/predictions_device_r*_f*.csv'))
if len(dev_files) == 25:
    dev = pd.read_csv(BASE / 'revision_rineng' / 'manifests' / 'device_prediction_splits.csv')
    dev_of = dict(zip(dev.Image_id, dev.device_label))
    per_rep = []
    cms = []
    for rep in range(1, 6):
        frames = [pd.read_csv(f) for f in dev_files if f'_r{rep}_' in f.name]
        d = pd.concat(frames, ignore_index=True)
        assert len(d) == 1710 and d.Image_id.is_unique
        yt = d.Image_id.map(dev_of).map({c: i for i, c in enumerate(DEVICES)}).values
        yp = d[[f'prob_{c}' for c in DEVICES]].values.argmax(1)
        cm = confusion_matrix(yt, yp, labels=range(3)).astype(float)
        cms.append(cm)
        mf1, prec, rec, f1 = macro_f1_from_cm(cm)
        per_rep.append({'repeat': rep, 'macro_f1': mf1,
                        'balanced_accuracy': float(balanced_accuracy_score(yt, yp)),
                        'accuracy': float(accuracy_score(yt, yp)),
                        **{f'recall_{DEVICES[i]}': float(rec[i]) for i in range(3)},
                        **{f'precision_{DEVICES[i]}': float(prec[i]) for i in range(3)}})
    per_rep = pd.DataFrame(per_rep)
    per_rep.to_csv(RES / 'DEVICE_PREDICTION_RESULTS.csv', index=False)
    # majority baseline (always Samsung) on full dataset
    yt_all = merged.Image_id.map(dev_of).map({c: i for i, c in enumerate(DEVICES)}).values
    cm_maj = confusion_matrix(yt_all, np.zeros_like(yt_all), labels=range(3)).astype(float)
    summary['device_prediction'] = {
        'macro_f1_mean': float(per_rep.macro_f1.mean()),
        'macro_f1_per_repeat': per_rep.macro_f1.tolist(),
        'balanced_accuracy_mean': float(per_rep.balanced_accuracy.mean()),
        'accuracy_mean': float(per_rep.accuracy.mean()),
        'majority_baseline': {'macro_f1': macro_f1_from_cm(cm_maj)[0],
                              'accuracy': float((yt_all == 0).mean()),
                              'balanced_accuracy': 1 / 3},
        'mean_row_normalized_confusion':
            np.round((np.array(cms) / np.array(cms).sum(axis=2, keepdims=True)).mean(0), 4).tolist()}
    print('device macro-F1', round(summary['device_prediction']['macro_f1_mean'], 4),
          'majority', round(summary['device_prediction']['majority_baseline']['macro_f1'], 4))
else:
    print('device predictions not yet available:', len(dev_files))

# tuning summary
tun_files = sorted(RES.glob('**/tuning_run_log.csv'))
if tun_files:
    tun = pd.read_csv(tun_files[0])
    tun.to_csv(RES / 'HYPERPARAMETER_SENSITIVITY.csv', index=False)
    summary['tuning'] = tun.round(4).to_dict('records')
    print(tun.to_string())

(RES / 'revision_r2_results_summary.json').write_text(json.dumps(summary, indent=1))
print('summary written')
