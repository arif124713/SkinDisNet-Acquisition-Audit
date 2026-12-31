#!/usr/bin/env python3
"""Generate revision experiment manifests (matched-count selections, device splits).

Deterministic; seeds recorded in the manifest files. Matching uses training
partitions only; evaluation folds are never touched.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(os.environ.get('SKINDISNET_WORKSPACE', '.'))
SPLITS = BASE / 'phase6_1_training_readiness' / 'splits'
OUT = BASE / 'revision_rineng' / 'manifests'
CLASSES = ['Atopic Dermatitis', 'Contact Dermatitis', 'Eczema', 'Scabies',
           'Seborrheic Dermatitis', 'Tinea Corporis']

spA = pd.read_csv(SPLITS / 'splits_E2_armA.csv')
spB = pd.read_csv(SPLITS / 'splits_E2_armB.csv')

rows, diag = [], []
for rep in range(1, 6):
    for fold in range(1, 6):
        a_tr = spA[(spA['repeat'] == rep) & (spA.fold == fold) & (spA.partition == 'train')]
        b_tr = spB[(spB['repeat'] == rep) & (spB.fold == fold) & (spB.partition == 'train')]
        b_te = spB[(spB['repeat'] == rep) & (spB.fold == fold) & (spB.partition == 'test')]
        target_n = len(a_tr)
        for cond, seed_base in [('matchedC', 20270100), ('matchedD', 20270200),
                                ('matchedD_seed2', 20270300)]:
            seed = seed_base + rep * 10 + fold
            rng = np.random.default_rng(seed)
            if cond == 'matchedC':
                idx = rng.permutation(len(b_tr))[:min(target_n, len(b_tr))]
                sel = b_tr.iloc[np.sort(idx)]
            else:
                parts = []
                for c in CLASSES:
                    avail = b_tr[b_tr.Diagnosis == c]
                    want = int((a_tr.Diagnosis == c).sum())
                    k = min(want, len(avail))
                    idx = rng.permutation(len(avail))[:k]
                    parts.append(avail.iloc[np.sort(idx)])
                sel = pd.concat(parts)
            for img in sel.Image_id:
                rows.append({'condition': cond, 'repeat': rep, 'fold': fold,
                             'Image_id': img, 'seed': seed})
            overlap = len(set(sel.Patient_id) & set(b_te.Patient_id))
            diag.append({'condition': cond, 'repeat': rep, 'fold': fold, 'seed': seed,
                         'target_train_images_E2A': target_n,
                         'original_E2B_train_images': len(b_tr),
                         'matched_train_images': len(sel),
                         'matched_unique_patients': sel.Patient_id.nunique(),
                         'E2A_unique_patients': a_tr.Patient_id.nunique(),
                         'original_E2B_unique_patients': b_tr.Patient_id.nunique(),
                         'overlap_patients_with_test': overlap,
                         'test_patients': b_te.Patient_id.nunique(),
                         **{f'train_{c[:2]}': int((sel.Diagnosis == c).sum()) for c in CLASSES},
                         **{f'E2A_train_{c[:2]}': int((a_tr.Diagnosis == c).sum()) for c in CLASSES}})
manifest = pd.DataFrame(rows)
manifest.to_csv(OUT / 'matched_selection_manifest.csv', index=False)
diag = pd.DataFrame(diag)
diag.to_csv(OUT / 'matching_diagnostics.csv', index=False)
print(diag.groupby('condition')[['target_train_images_E2A', 'matched_train_images',
      'matched_unique_patients', 'E2A_unique_patients', 'overlap_patients_with_test']]
      .mean().round(1).to_string())

# ---- device prediction splits: patient-independent, stratified by patient device ----
merged = spA.drop_duplicates('Image_id')[['Image_id', 'Patient_id', 'Diagnosis', 'device_label']]
# exclusive patient device (P_101 -> Samsung, majority of images)
pat_dev = (merged.groupby(['Patient_id', 'device_label']).size().reset_index(name='n')
           .sort_values('n', ascending=False).drop_duplicates('Patient_id')
           .set_index('Patient_id')['device_label'])
merged['patient_device'] = merged.Patient_id.map(pat_dev)
print('patient device counts:', pat_dev.value_counts().to_dict())
dev_rows = []
for rep in range(1, 6):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20270400 + rep)
    # stratify on patient device, group on patient: use one row per patient for splitting
    pats = pat_dev.reset_index()
    for fold, (tr_idx, te_idx) in enumerate(
            sgkf.split(pats, pats.device_label, groups=pats.Patient_id), start=1):
        test_pats = set(pats.iloc[te_idx].Patient_id)
        # inner val: 15% of training patients, stratified, seed fixed
        tr_pats = pats.iloc[tr_idx]
        rng = np.random.default_rng(20270500 + rep * 10 + fold)
        val_pats = set()
        for dev, g in tr_pats.groupby('device_label'):
            k = max(1, round(0.15 * len(g)))
            val_pats.update(rng.choice(g.Patient_id.values, size=k, replace=False))
        for r in merged.itertuples():
            part = 'test' if r.Patient_id in test_pats else ('val' if r.Patient_id in val_pats else 'train')
            dev_rows.append({'repeat': rep, 'fold': fold, 'Image_id': r.Image_id,
                             'Patient_id': r.Patient_id, 'device_label': r.device_label,
                             'patient_device': r.patient_device, 'partition': part})
dev = pd.DataFrame(dev_rows)
dev.to_csv(OUT / 'device_prediction_splits.csv', index=False)
print(dev.groupby(['partition', 'device_label']).agg(
    images=('Image_id', 'count'), patients=('Patient_id', 'nunique')).to_string())
# integrity: no patient in two partitions within a cell
bad = dev.groupby(['repeat', 'fold', 'Patient_id']).partition.nunique()
assert (bad == 1).all()
print('device split patient-integrity: PASS')
