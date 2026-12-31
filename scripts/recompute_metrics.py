#!/usr/bin/env python3
"""Independent metrics recomputation for SkinDisNet RiE revision.

Loads raw OOF prediction CSVs only (plus split/manifest files for true labels,
device labels and count audits) and recomputes, from scratch (numpy/pandas,
no sklearn metric functions):
  * pooled-per-repeat, repeat-averaged macro-F1 for matchedA / matchedB /
    matchedB_seed2 / effnet_E2A / effnet_E2B / device / frozen E2A / frozen E2B
  * class-wise precision/recall/F1 (mean over repeats) and confusion matrices
    (mean row-normalized + pooled counts over 5 repeats)
  * contrasts: matched (B-A), EfficientNet (E2B-E2A), frozen theta3 (E2B-E2A),
    Samsung-only subgroup contrast (frozen predictions restricted to
    device_label == 'SM-A505F' images)
  * paired patient-cluster bootstrap 95% CIs (2,000 reps) for matched
    (seed 20271001) and EfficientNet (seed 20271002), replicating the exact
    construction in scripts/analyze_revision.py, and for Samsung-only
    (seed 20261231, replicating revision_cmpb/revision_analyses.py).
    CIs are conditional on the fixed OOF predictions: patients are resampled
    with replacement, the same resample is applied to both arms (paired),
    macro-F1 is repeat-averaged within each replicate, and the CI is the
    2.5/97.5 percentile interval. They do not include training, split or
    subsample-draw variability.
  * seen/unseen 25-cell descriptive audit (E2B cells; patient-level
    aggregation = argmax of mean probability vector per patient within cell,
    fixed 6-class macro-F1, zero_division=0; as in revision_cmpb).
  * matched-count, EfficientNet-config, device-split-integrity and
    Samsung-inclusion audits.

GPS/EXIF files are never opened. validated_merged_dataset.csv is read with
usecols=['Image_id','Patient_id','Diagnosis'] only.

Outputs (this directory):
  METRICS_INDEPENDENT_RECOMPUTATION.csv
  matched_count_audit.csv, efficientnet_audit.csv, device_prediction_audit.csv
  seen_unseen_25cell_audit.csv, samsung_only_audit.csv
  classwise_confusion_recomputed.csv (supplementary detail)

Run: python recompute_metrics.py [--workspace DIR]  (or set SKINDISNET_WORKSPACE
to the research workspace root; expects the project-record layout described
in docs/reproducibility.md — frozen predictions/manifests are not in this repo)
"""
import argparse, json, os
from pathlib import Path
_ap = argparse.ArgumentParser(description='Independent metrics recomputation for SkinDisNet RiE revision.')
_ap.add_argument('--workspace', default=os.environ.get("SKINDISNET_WORKSPACE", "."),
                 help='research workspace root (default: $SKINDISNET_WORKSPACE or .)')
_args = _ap.parse_args()

import numpy as np
import pandas as pd

BASE = Path(_args.workspace)
RINENG = BASE / "revision_rineng"
AUDIT = RINENG / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)
SPLITS = BASE / "phase6_1_training_readiness" / "splits"
FROZEN_PRED = BASE / "phase9b10_execution" / "verification_bundle" / "predictions"

CLASSES = ["Atopic Dermatitis", "Contact Dermatitis", "Eczema", "Scabies",
           "Seborrheic Dermatitis", "Tinea Corporis"]
DEVICES = ["SM-A505F", "realme C25s", "iPhone 14 Pro Max"]
C2I = {c: i for i, c in enumerate(CLASSES)}
D2I = {c: i for i, c in enumerate(DEVICES)}
NBOOT = 2000

# ---------------------------------------------------------------- load frames
merged = pd.read_csv(BASE / "phase3_dataset_audit" / "validated_merged_dataset.csv",
                     usecols=["Image_id", "Patient_id", "Diagnosis"])
assert len(merged) == 1710 and merged.Image_id.is_unique
diag_of = dict(zip(merged.Image_id, merged.Diagnosis))
pat_of = dict(zip(merged.Image_id, merged.Patient_id))
patients = sorted(merged.Patient_id.unique())
assert len(patients) == 416
p2i = {p: i for i, p in enumerate(patients)}
# one diagnosis per patient (needed for patient-level aggregation)
assert merged.groupby("Patient_id").Diagnosis.nunique().max() == 1

sp = {k: pd.read_csv(SPLITS / f) for k, f in [
    ("A", "splits_E2_armA.csv"), ("B", "splits_E2_armB.csv"),
    ("A_matched", "splits_E2_armA_matched.csv"),
    ("B_matched", "splits_E2_armB_matched.csv")]}
device_of = (sp["A"].drop_duplicates("Image_id")
             .set_index("Image_id")["device_label"].to_dict())
assert len(device_of) == 1710
dev_manifest = pd.read_csv(RINENG / "manifests" / "device_prediction_splits.csv")
seed2_manifest = pd.read_csv(RINENG / "manifests" / "matchedB_seed2_manifest.csv")
matched_fold_counts = pd.read_csv(SPLITS / "matched_fold_counts.csv")
seed_table = pd.read_csv(SPLITS / "seed_table.csv")


def cell_ids(frame, rep, fold, partition):
    c = frame[(frame["repeat"] == rep) & (frame.fold == fold)
              & (frame.partition == partition)]
    return c.Image_id.tolist()


def test_sets(frame):
    return {(r, f): set(cell_ids(frame, r, f, "test"))
            for r in range(1, 6) for f in range(1, 6)}


# ------------------------------------------------------------------- metrics
def cm_from(yt, yp, n):
    cm = np.zeros((n, n))
    np.add.at(cm, (np.asarray(yt), np.asarray(yp)), 1.0)
    return cm


def prf_from_cm(cm):
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(len(tp)), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(len(tp)), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(tp)),
                   where=(prec + rec) > 0)
    return prec, rec, f1


def macro_f1_cm(cm):
    return float(prf_from_cm(cm)[2].mean())


def load_condition(name, path_fn, classes, true_map, expected_tests):
    """25 files -> {rep: pooled OOF df with true_idx/pred_idx/patient_idx}.

    Verifies per-file test-set identity vs the split manifest, Patient_id
    agreement with the merged dataset, probability rows summing to 1, and
    pooled coverage (1,710 unique images per repeat)."""
    pooled, files = {}, []
    for rep in range(1, 6):
        frames = []
        for fold in range(1, 6):
            p = path_fn(rep, fold)
            assert p.exists(), f"{name}: missing {p}"
            files.append(p)
            d = pd.read_csv(p)
            assert set(d.Image_id) == expected_tests[(rep, fold)], \
                f"{name} r{rep}f{fold}: test set != manifest"
            assert (d.Patient_id == d.Image_id.map(pat_of)).all(), \
                f"{name} r{rep}f{fold}: Patient_id mismatch"
            probs = d[[f"prob_{c}" for c in classes]].values
            assert np.allclose(probs.sum(1), 1.0, atol=1e-4), \
                f"{name} r{rep}f{fold}: prob rows do not sum to 1"
            if "true_label" in d.columns:  # frozen files
                assert (d.true_label == d.Image_id.map(diag_of)).all()
            if "predicted_label" in d.columns:
                assert (d.predicted_label ==
                        [classes[i] for i in probs.argmax(1)]).all()
            d = d[["Image_id", "Patient_id"]].copy()
            d["true_idx"] = d.Image_id.map(true_map).map(
                {c: i for i, c in enumerate(classes)})
            d["pred_idx"] = probs.argmax(1)
            d["patient_idx"] = d.Patient_id.map(p2i)
            d["repeat"], d["fold"] = rep, fold
            frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        assert len(d) == 1710 and d.Image_id.is_unique, f"{name} r{rep} coverage"
        pooled[rep] = d
    return pooled, files


def summarise(pooled, n_classes):
    """Repeat-averaged macro-F1, class-wise P/R/F1, confusion, accuracy."""
    per_rep, cms, prfs, accs, balaccs = [], [], [], [], []
    for rep in range(1, 6):
        d = pooled[rep]
        cm = cm_from(d.true_idx, d.pred_idx, n_classes)
        cms.append(cm)
        p, r, f = prf_from_cm(cm)
        prfs.append((p, r, f))
        per_rep.append(float(f.mean()))
        accs.append(float((d.true_idx == d.pred_idx).mean()))
        balaccs.append(float(r.mean()))  # mean per-class recall
    cms = np.array(cms)
    P = np.array([x[0] for x in prfs]); R = np.array([x[1] for x in prfs])
    F = np.array([x[2] for x in prfs])
    return {
        "macro_f1_mean": float(np.mean(per_rep)), "per_repeat": per_rep,
        "accuracy_mean": float(np.mean(accs)),
        "balanced_accuracy_mean": float(np.mean(balaccs)),
        "precision_mean": P.mean(0), "recall_mean": R.mean(0),
        "f1_mean": F.mean(0),
        "support": cms[0].sum(1).astype(int),
        "mean_row_normalized": (cms / cms.sum(axis=2, keepdims=True)).mean(0),
        "pooled_counts": cms.sum(0).astype(int),
    }


def paired_bootstrap(pooled_a, pooled_b, seed, frame_patients):
    """Paired patient-cluster bootstrap, predictions fixed, repeat-averaged.

    Exact construction of analyze_revision.py: rng.choice(N, N, replace=True)
    over the sorted patient frame, multiplicity weights, weighted confusion
    matrix per repeat, mean over 5 repeats, percentile CI."""
    n = len(frame_patients)
    idx = {p: i for i, p in enumerate(frame_patients)}

    def prep(pooled):
        return [(d.true_idx.values, d.pred_idx.values,
                 d.Patient_id.map(idx).values) for d in pooled.values()]

    pa, pb = prep(pooled_a), prep(pooled_b)
    ncls = int(max(max(x[0].max(), x[1].max()) for x in pa + pb)) + 1

    def w_f1(yt, yp, w):
        cm = np.zeros((ncls, ncls))
        np.add.at(cm, (yt, yp), w)
        return macro_f1_cm(cm)

    rng = np.random.default_rng(seed)
    out = {"a": [], "b": [], "delta": []}
    for _ in range(NBOOT):
        sample = rng.choice(n, size=n, replace=True)
        mult = np.bincount(sample, minlength=n).astype(float)
        va = np.mean([w_f1(yt, yp, mult[pi]) for yt, yp, pi in pa])
        vb = np.mean([w_f1(yt, yp, mult[pi]) for yt, yp, pi in pb])
        out["a"].append(va); out["b"].append(vb); out["delta"].append(vb - va)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in out.items()}


# ------------------------------------------------------------- load conditions
RES = RINENG / "results"
CONDS = {
    "matchedA": (lambda r, f: RES / "matched_ab/out/matchedA" /
                 f"predictions_matchedA_r{r}_f{f}.csv", CLASSES, diag_of,
                 test_sets(sp["A_matched"])),
    "matchedB": (lambda r, f: RES / "matched_ab/out/matchedB" /
                 f"predictions_matchedB_r{r}_f{f}.csv", CLASSES, diag_of,
                 test_sets(sp["B_matched"])),
    "matchedB_seed2": (lambda r, f: RES / "colab/out/matchedB_seed2" /
                       f"predictions_matchedB_seed2_r{r}_f{f}.csv", CLASSES,
                       diag_of, test_sets(sp["B"])),
    "effnet_E2A": (lambda r, f: RES / "effnet/out/effnet_E2A" /
                   f"predictions_effnet_E2A_r{r}_f{f}.csv", CLASSES, diag_of,
                   test_sets(sp["A"])),
    "effnet_E2B": (lambda r, f: RES / "effnet/out/effnet_E2B" /
                   f"predictions_effnet_E2B_r{r}_f{f}.csv", CLASSES, diag_of,
                   test_sets(sp["B"])),
    "device": (lambda r, f: RES / "colab/out/device" /
               f"predictions_device_r{r}_f{f}.csv", DEVICES, device_of,
               {(r, f): set(dev_manifest[(dev_manifest["repeat"] == r)
                                          & (dev_manifest.fold == f)
                                          & (dev_manifest.partition == "test")]
                             .Image_id)
                for r in range(1, 6) for f in range(1, 6)}),
    "frozen_E2A": (lambda r, f: FROZEN_PRED / f"predictions_E2A_r{r}_f{f}.csv",
                   CLASSES, diag_of, test_sets(sp["A"])),
    "frozen_E2B": (lambda r, f: FROZEN_PRED / f"predictions_E2B_r{r}_f{f}.csv",
                   CLASSES, diag_of, test_sets(sp["B"])),
}
pooled, cond_files, summ = {}, {}, {}
for name, (fn, classes, tmap, tests) in CONDS.items():
    pooled[name], cond_files[name] = load_condition(name, fn, classes, tmap, tests)
    summ[name] = summarise(pooled[name], len(classes))
    print(f"{name}: macro-F1 {summ[name]['macro_f1_mean']:.6f} "
          f"per-repeat {[round(x, 4) for x in summ[name]['per_repeat']]} "
          f"({len(cond_files[name])}/25 files, coverage OK)")

# Samsung-only: frozen predictions restricted to SM-A505F images
sam_ids = {i for i, d in device_of.items() if d == "SM-A505F"}
sam_patients = sorted({pat_of[i] for i in sam_ids})
sam_pooled = {arm: {r: pooled[f"frozen_{arm}"][r][
                        pooled[f"frozen_{arm}"][r].Image_id.isin(sam_ids)]
                    .reset_index(drop=True) for r in range(1, 6)}
              for arm in ("E2A", "E2B")}
sam_summ = {arm: summarise(sam_pooled[arm], 6) for arm in ("E2A", "E2B")}
print(f"Samsung-only: {len(sam_ids)} images, {len(sam_patients)} patients; "
      f"E2A {sam_summ['E2A']['macro_f1_mean']:.6f} "
      f"E2B {sam_summ['E2B']['macro_f1_mean']:.6f}")

# bootstraps (feasible: seconds each)
boot_matched = paired_bootstrap(pooled["matchedA"], pooled["matchedB"],
                                seed=20271001, frame_patients=patients)
boot_effnet = paired_bootstrap(pooled["effnet_E2A"], pooled["effnet_E2B"],
                               seed=20271002, frame_patients=patients)
boot_samsung = paired_bootstrap(sam_pooled["E2A"], sam_pooled["E2B"],
                                seed=20261231, frame_patients=sam_patients)
print("matched contrast CI", boot_matched["delta"])
print("effnet contrast CI", boot_effnet["delta"])
print("samsung contrast CI", boot_samsung["delta"])

# ------------------------------------------------------------ seen / unseen
# Patient-level aggregation per E2B cell from frozen E2B probabilities.
cells = []
for rep in range(1, 6):
    for fold in range(1, 6):
        d = pd.read_csv(FROZEN_PRED / f"predictions_E2B_r{rep}_f{fold}.csv")
        cell = sp["B"][(sp["B"]["repeat"] == rep) & (sp["B"].fold == fold)]
        train_pat = set(cell[cell.partition == "train"].Patient_id)
        val_pat = set(cell[cell.partition == "val"].Patient_id)
        prob_cols = [f"prob_{c}" for c in CLASSES]
        g = d.groupby("Patient_id")
        pa = g[prob_cols].mean()
        pa["pred_idx"] = pa.values.argmax(1)
        pa["true_idx"] = g["true_label"].first().map(C2I)
        pa["n_images"] = g.size()
        pa = pa.reset_index()
        d["pred_idx"] = d[prob_cols].values.argmax(1)
        d["true_idx"] = d.true_label.map(C2I)
        for grp, mask_pa, mask_img in [
                ("seen", pa.Patient_id.isin(train_pat),
                 d.Patient_id.isin(train_pat)),
                ("unseen", ~pa.Patient_id.isin(train_pat),
                 ~d.Patient_id.isin(train_pat))]:
            gp, gi = pa[mask_pa], d[mask_img]
            cells.append({
                "record_type": "cell", "repeat": rep, "fold": fold, "group": grp,
                "n_patients": len(gp), "n_images": len(gi),
                "macro_f1_patient_level": macro_f1_cm(
                    cm_from(gp.true_idx, gp.pred_idx, 6)),
                "accuracy_patient_level": float(
                    (gp.true_idx == gp.pred_idx).mean()),
                "macro_f1_image_level": macro_f1_cm(
                    cm_from(gi.true_idx, gi.pred_idx, 6)),
                "accuracy_image_level": float(
                    (gi.true_idx == gi.pred_idx).mean()),
                "classes_present_patients": int(gp.true_idx.nunique()),
                **{f"patients_{s}": int((gp.true_idx == i).sum())
                   for i, s in enumerate(["AD", "CD", "EC", "SC", "SD", "TC"])},
                "unseen_in_val_not_train_patients": int(
                    len((set(pa.Patient_id) - train_pat) & val_pat))
                if grp == "unseen" else "",
                "notes": "descriptive only; seen = patient in E2B train "
                         "partition of this cell; patient-level = argmax of "
                         "mean prob vector; fixed 6-class macro-F1",
            })
cells_df = pd.DataFrame(cells)


def desc(s):
    return {"median": float(s.median()), "q1": float(s.quantile(.25)),
            "q3": float(s.quantile(.75)),
            "iqr": float(s.quantile(.75) - s.quantile(.25)),
            "mean": float(s.mean()), "min": float(s.min()),
            "max": float(s.max())}


su_desc = {}
su_rows = list(cells)
for grp in ("seen", "unseen"):
    g = cells_df[cells_df.group == grp]
    su_desc[grp] = {m: desc(g[m]) for m in
                    ["macro_f1_patient_level", "macro_f1_image_level",
                     "n_patients", "n_images"]}
    for metric, dd in su_desc[grp].items():
        su_rows.append({"record_type": "summary_25_cells", "repeat": "",
                        "fold": "", "group": grp, "n_patients": "",
                        "n_images": "", "macro_f1_patient_level": "",
                        "accuracy_patient_level": "",
                        "macro_f1_image_level": "",
                        "accuracy_image_level": "",
                        "classes_present_patients": "",
                        "summary_metric": metric,
                        **{f"summary_{k}": v for k, v in dd.items()},
                        "notes": "descriptive only, across 25 cells"})
pd.DataFrame(su_rows).to_csv(AUDIT / "seen_unseen_25cell_audit.csv", index=False)
print("seen median", su_desc["seen"]["macro_f1_patient_level"]["median"],
      "unseen median", su_desc["unseen"]["macro_f1_patient_level"]["median"])

# ------------------------------------------------------- METRICS main table
SRC = {
    "matchedA": "results/matched_ab/out/matchedA/predictions_matchedA_r*_f*.csv (25)",
    "matchedB": "results/matched_ab/out/matchedB/predictions_matchedB_r*_f*.csv (25)",
    "matchedB_seed2": "results/colab/out/matchedB_seed2/predictions_matchedB_seed2_r*_f*.csv (25)",
    "effnet_E2A": "results/effnet/out/effnet_E2A/predictions_effnet_E2A_r*_f*.csv (25)",
    "effnet_E2B": "results/effnet/out/effnet_E2B/predictions_effnet_E2B_r*_f*.csv (25)",
    "device": "results/colab/out/device/predictions_device_r*_f*.csv (25)",
    "frozen_E2A": "phase9b10_execution/verification_bundle/predictions/predictions_E2A_r*_f*.csv (25)",
    "frozen_E2B": "phase9b10_execution/verification_bundle/predictions/predictions_E2B_r*_f*.csv (25)",
}
BOOT_NOTE = ("paired patient-cluster bootstrap, 2000 reps, predictions fixed "
             "(CI conditional on fixed OOF predictions; excludes training/"
             "split/subsampling variability), repeat-averaged, percentile CI")
rows = []


def add(exp, metric, manuscript, recomputed, source, notes=""):
    if manuscript is None or manuscript == "":
        status, diff = "Recomputed (no manuscript claim)", ""
    else:
        diff = recomputed - manuscript
        # manuscript claims are rounded to 3 dp: verified iff recomputed
        # rounds to the claimed value; full-precision summary-file values
        # (class-wise rows) verified iff agreement to <1e-6
        status = ("Verified" if abs(round(recomputed, 3) - manuscript) < 1e-9
                  or abs(diff) < 1e-6 else "MISMATCH")
    rows.append({"Experiment": exp, "Metric": metric,
                 "Manuscript value": manuscript,
                 "Recomputed value": recomputed, "Difference": diff,
                 "Raw prediction source": source,
                 "Verified status": status, "Notes": notes})


M = summ
add("Matched-count", "matchedA macro-F1 (repeat-averaged pooled OOF)", 0.356,
    M["matchedA"]["macro_f1_mean"], SRC["matchedA"],
    f"per-repeat {[round(x,4) for x in M['matchedA']['per_repeat']]}")
add("Matched-count", "matchedB macro-F1 (repeat-averaged pooled OOF)", 0.756,
    M["matchedB"]["macro_f1_mean"], SRC["matchedB"],
    f"per-repeat {[round(x,4) for x in M['matchedB']['per_repeat']]}")
add("Matched-count", "matchedB_seed2 macro-F1", 0.756,
    M["matchedB_seed2"]["macro_f1_mean"], SRC["matchedB_seed2"],
    f"per-repeat {[round(x,4) for x in M['matchedB_seed2']['per_repeat']]}; "
    "second subsample draw, same E2B training seeds")
add("Matched-count", "contrast matchedB - matchedA", 0.400,
    M["matchedB"]["macro_f1_mean"] - M["matchedA"]["macro_f1_mean"],
    SRC["matchedA"] + " + " + SRC["matchedB"])
add("Matched-count", "contrast 95% CI lower", 0.353, boot_matched["delta"][0],
    SRC["matchedA"] + " + " + SRC["matchedB"], BOOT_NOTE + "; seed 20271001")
add("Matched-count", "contrast 95% CI upper", 0.434, boot_matched["delta"][1],
    SRC["matchedA"] + " + " + SRC["matchedB"], BOOT_NOTE + "; seed 20271001")
add("Matched-count", "matchedA 95% CI lower", None, boot_matched["a"][0],
    SRC["matchedA"], BOOT_NOTE + "; seed 20271001")
add("Matched-count", "matchedA 95% CI upper", None, boot_matched["a"][1],
    SRC["matchedA"], BOOT_NOTE + "; seed 20271001")
add("Matched-count", "matchedB 95% CI lower", None, boot_matched["b"][0],
    SRC["matchedB"], BOOT_NOTE + "; seed 20271001")
add("Matched-count", "matchedB 95% CI upper", None, boot_matched["b"][1],
    SRC["matchedB"], BOOT_NOTE + "; seed 20271001")

add("EfficientNet-B0", "effnet E2A macro-F1", 0.384,
    M["effnet_E2A"]["macro_f1_mean"], SRC["effnet_E2A"],
    f"per-repeat {[round(x,4) for x in M['effnet_E2A']['per_repeat']]}")
add("EfficientNet-B0", "effnet E2B macro-F1", 0.758,
    M["effnet_E2B"]["macro_f1_mean"], SRC["effnet_E2B"],
    f"per-repeat {[round(x,4) for x in M['effnet_E2B']['per_repeat']]}")
add("EfficientNet-B0", "contrast effnet E2B - E2A", 0.373,
    M["effnet_E2B"]["macro_f1_mean"] - M["effnet_E2A"]["macro_f1_mean"],
    SRC["effnet_E2A"] + " + " + SRC["effnet_E2B"])
add("EfficientNet-B0", "contrast 95% CI lower", 0.319, boot_effnet["delta"][0],
    SRC["effnet_E2A"] + " + " + SRC["effnet_E2B"], BOOT_NOTE + "; seed 20271002")
add("EfficientNet-B0", "contrast 95% CI upper", 0.421, boot_effnet["delta"][1],
    SRC["effnet_E2A"] + " + " + SRC["effnet_E2B"], BOOT_NOTE + "; seed 20271002")
add("EfficientNet-B0", "effnet E2A 95% CI lower", None, boot_effnet["a"][0],
    SRC["effnet_E2A"], BOOT_NOTE + "; seed 20271002")
add("EfficientNet-B0", "effnet E2A 95% CI upper", None, boot_effnet["a"][1],
    SRC["effnet_E2A"], BOOT_NOTE + "; seed 20271002")
add("EfficientNet-B0", "effnet E2B 95% CI lower", None, boot_effnet["b"][0],
    SRC["effnet_E2B"], BOOT_NOTE + "; seed 20271002")
add("EfficientNet-B0", "effnet E2B 95% CI upper", None, boot_effnet["b"][1],
    SRC["effnet_E2B"], BOOT_NOTE + "; seed 20271002")

# device
dev = M["device"]
add("Device prediction", "macro-F1 (repeat-averaged pooled OOF)", 0.666,
    dev["macro_f1_mean"], SRC["device"],
    f"per-repeat {[round(x,4) for x in dev['per_repeat']]}")
add("Device prediction", "balanced accuracy", 0.694,
    dev["balanced_accuracy_mean"], SRC["device"],
    "mean per-class recall, repeat-averaged")
add("Device prediction", "accuracy", None, dev["accuracy_mean"], SRC["device"])
# majority baseline: always SM-A505F on all 1,710 images
yt_all = merged.Image_id.map(device_of).map(D2I).values
cm_maj = cm_from(yt_all, np.zeros_like(yt_all), 3)
add("Device prediction", "majority baseline macro-F1 (always SM-A505F)", 0.319,
    macro_f1_cm(cm_maj), "device labels from splits_E2_armA.csv device_label",
    f"support {cm_maj.sum(1).astype(int).tolist()} for {DEVICES}")
add("Device prediction", "majority baseline accuracy", None,
    float((yt_all == 0).mean()), "device labels from splits_E2_armA.csv")
add("Device prediction", "majority baseline balanced accuracy", None, 1 / 3,
    "analytic")
for i, dname in enumerate(DEVICES):
    claim = {"SM-A505F": 0.959, "realme C25s": 0.525,
             "iPhone 14 Pro Max": 0.600}[dname]
    label = {"SM-A505F": "Samsung (SM-A505F)", "realme C25s": "realme C25s",
             "iPhone 14 Pro Max": "iPhone 14 Pro Max"}[dname]
    add("Device prediction", f"recall {label}", claim,
        float(dev["recall_mean"][i]), SRC["device"],
        f"support {int(dev['support'][i])} images/repeat")
    add("Device prediction", f"precision {label}", None,
        float(dev["precision_mean"][i]), SRC["device"])
    add("Device prediction", f"F1 {label}", None,
        float(dev["f1_mean"][i]), SRC["device"])

# Samsung-only
add("Samsung-only subgroup", "E2A macro-F1 (Samsung images only)", None,
    sam_summ["E2A"]["macro_f1_mean"], SRC["frozen_E2A"],
    f"restricted to {len(sam_ids)} SM-A505F images / {len(sam_patients)} "
    f"patients; per-repeat {[round(x,4) for x in sam_summ['E2A']['per_repeat']]}")
add("Samsung-only subgroup", "E2B macro-F1 (Samsung images only)", None,
    sam_summ["E2B"]["macro_f1_mean"], SRC["frozen_E2B"],
    f"per-repeat {[round(x,4) for x in sam_summ['E2B']['per_repeat']]}")
add("Samsung-only subgroup", "contrast E2B - E2A (Samsung only)", 0.391,
    sam_summ["E2B"]["macro_f1_mean"] - sam_summ["E2A"]["macro_f1_mean"],
    SRC["frozen_E2A"] + " + " + SRC["frozen_E2B"],
    "image-level device restriction; P_101 contributes 3 Samsung images, "
    "its iPhone image excluded")
add("Samsung-only subgroup", "contrast 95% CI lower", 0.333,
    boot_samsung["delta"][0], SRC["frozen_E2A"] + " + " + SRC["frozen_E2B"],
    BOOT_NOTE + "; seed 20261231; frame = 364 Samsung patients; claim from "
    "CMPB revision summary")
add("Samsung-only subgroup", "contrast 95% CI upper", 0.433,
    boot_samsung["delta"][1], SRC["frozen_E2A"] + " + " + SRC["frozen_E2B"],
    BOOT_NOTE + "; seed 20261231; claim from CMPB revision summary")

# seen / unseen
add("Seen/unseen 25 cells", "seen patient-level macro-F1 median (25 cells)",
    0.821, su_desc["seen"]["macro_f1_patient_level"]["median"],
    SRC["frozen_E2B"] + " + splits_E2_armB.csv",
    f"IQR [{su_desc['seen']['macro_f1_patient_level']['q1']:.4f}, "
    f"{su_desc['seen']['macro_f1_patient_level']['q3']:.4f}]; descriptive only")
add("Seen/unseen 25 cells", "unseen patient-level macro-F1 median (25 cells)",
    0.316, su_desc["unseen"]["macro_f1_patient_level"]["median"],
    SRC["frozen_E2B"] + " + splits_E2_armB.csv",
    f"IQR [{su_desc['unseen']['macro_f1_patient_level']['q1']:.4f}, "
    f"{su_desc['unseen']['macro_f1_patient_level']['q3']:.4f}]; descriptive only")
for grp in ("seen", "unseen"):
    for q in ("q1", "q3", "iqr", "mean", "min", "max"):
        add("Seen/unseen 25 cells",
            f"{grp} patient-level macro-F1 {q} (25 cells)", None,
            su_desc[grp]["macro_f1_patient_level"][q],
            SRC["frozen_E2B"], "descriptive only")
    add("Seen/unseen 25 cells",
        f"{grp} image-level macro-F1 median (25 cells)", None,
        su_desc[grp]["macro_f1_image_level"]["median"], SRC["frozen_E2B"],
        "descriptive only")

# frozen headline + theta3
add("Frozen headline", "E2A macro-F1", 0.364, M["frozen_E2A"]["macro_f1_mean"],
    SRC["frozen_E2A"],
    f"per-repeat {[round(x,4) for x in M['frozen_E2A']['per_repeat']]}")
add("Frozen headline", "E2B macro-F1", 0.750, M["frozen_E2B"]["macro_f1_mean"],
    SRC["frozen_E2B"],
    f"per-repeat {[round(x,4) for x in M['frozen_E2B']['per_repeat']]}")
add("Frozen headline", "theta3 = E2B - E2A", 0.385,
    M["frozen_E2B"]["macro_f1_mean"] - M["frozen_E2A"]["macro_f1_mean"],
    SRC["frozen_E2A"] + " + " + SRC["frozen_E2B"],
    "point estimate only; theta3 bootstrap CI not recomputed here (Phase 10 "
    "seed/construction not among supplied artifacts)")

# class-wise rows vs existing summary files (not manuscript claims)
cw_sources = {
    "matchedA": RES / "classwise_matchedA.csv",
    "matchedB": RES / "classwise_matchedB.csv",
    "matchedB_seed2": RES / "classwise_matchedB_seed2.csv",
    "effnet_E2A": RES / "classwise_effnet_E2A.csv",
    "effnet_E2B": RES / "classwise_effnet_E2B.csv",
    "frozen_E2A": BASE / "revision_cmpb/results/analysisA_classwise_E2A.csv",
    "frozen_E2B": BASE / "revision_cmpb/results/analysisA_classwise_E2B.csv",
}
for cond, path in cw_sources.items():
    ref = pd.read_csv(path).set_index("class")
    for i, c in enumerate(CLASSES):
        for metric, key, col in [("precision", "precision_mean", "precision_mean"),
                                 ("recall", "recall_mean", "recall_mean"),
                                 ("F1", "f1_mean", "f1_mean")]:
            add(f"Class-wise {cond}", f"{c} {metric} (mean over repeats)",
                float(ref.loc[c, col]), float(M[cond][key][i]), SRC[cond],
                f"'Manuscript value' = existing summary file {path.name} "
                "(full precision); support "
                f"{int(M[cond]['support'][i])} images/repeat")
for arm in ("E2A", "E2B"):
    ref = pd.read_csv(BASE / "revision_cmpb/results" /
                      f"analysisD_classwise_samsung_{arm}.csv").set_index("class")
    for i, c in enumerate(CLASSES):
        for metric, key in [("precision", "precision_mean"),
                            ("recall", "recall_mean"), ("F1", "f1_mean")]:
            add(f"Class-wise Samsung {arm}", f"{c} {metric} (mean over repeats)",
                float(ref.loc[c, key]), float(sam_summ[arm][key][i]),
                SRC[f"frozen_{arm}"],
                "'Manuscript value' = CMPB analysisD classwise file; "
                f"support {int(sam_summ[arm]['support'][i])} Samsung images")

metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(AUDIT / "METRICS_INDEPENDENT_RECOMPUTATION.csv", index=False)
print(metrics_df["Verified status"].value_counts().to_dict())
bad = metrics_df[metrics_df["Verified status"] == "MISMATCH"]
if len(bad):
    print("MISMATCHES:\n", bad.to_string())

# supplementary class-wise + confusion detail
detail = []
for cond in CONDS:
    classes = DEVICES if cond == "device" else CLASSES
    s = M[cond]
    for i, c in enumerate(classes):
        detail.append({"record_type": "classwise", "condition": cond,
                       "true_class": c, "predicted_class": "",
                       "precision_mean": s["precision_mean"][i],
                       "recall_mean": s["recall_mean"][i],
                       "f1_mean": s["f1_mean"][i],
                       "support_images_per_repeat": int(s["support"][i]),
                       "mean_row_normalized": "",
                       "pooled_count_5_repeats": ""})
        for j, pc in enumerate(classes):
            detail.append({"record_type": "confusion", "condition": cond,
                           "true_class": c, "predicted_class": pc,
                           "precision_mean": "", "recall_mean": "",
                           "f1_mean": "",
                           "support_images_per_repeat": int(s["support"][i]),
                           "mean_row_normalized":
                               s["mean_row_normalized"][i, j],
                           "pooled_count_5_repeats":
                               int(s["pooled_counts"][i, j])})
for arm in ("E2A", "E2B"):
    s = sam_summ[arm]
    for i, c in enumerate(CLASSES):
        detail.append({"record_type": "classwise", "condition": f"samsung_{arm}",
                       "true_class": c, "predicted_class": "",
                       "precision_mean": s["precision_mean"][i],
                       "recall_mean": s["recall_mean"][i],
                       "f1_mean": s["f1_mean"][i],
                       "support_images_per_repeat": int(s["support"][i]),
                       "mean_row_normalized": "", "pooled_count_5_repeats": ""})
        for j, pc in enumerate(CLASSES):
            detail.append({"record_type": "confusion",
                           "condition": f"samsung_{arm}", "true_class": c,
                           "predicted_class": pc, "precision_mean": "",
                           "recall_mean": "", "f1_mean": "",
                           "support_images_per_repeat": int(s["support"][i]),
                           "mean_row_normalized": s["mean_row_normalized"][i, j],
                           "pooled_count_5_repeats": int(s["pooled_counts"][i, j])})
pd.DataFrame(detail).to_csv(AUDIT / "classwise_confusion_recomputed.csv",
                            index=False)

# ---------------------------------------------------------- matched counts
def class_counts(ids):
    s = pd.Series([diag_of[i] for i in ids]).value_counts()
    return {c: int(s.get(c, 0)) for c in CLASSES}


mc_rows = []
for rep in range(1, 6):
    for fold in range(1, 6):
        target = int(matched_fold_counts[
            (matched_fold_counts["repeat"] == rep)
            & (matched_fold_counts.fold == fold)].target_train_images.iloc[0])
        arms = {}
        for arm, frame, orig in [("matchedA", sp["A_matched"], sp["A"]),
                                 ("matchedB", sp["B_matched"], sp["B"])]:
            train = cell_ids(frame, rep, fold, "train")
            val = cell_ids(frame, rep, fold, "val")
            test = cell_ids(frame, rep, fold, "test")
            excl = cell_ids(frame, rep, fold, "excluded_matched_subsample")
            orig_train = set(cell_ids(orig, rep, fold, "train"))
            arms[arm] = train
            mc_rows.append({
                "record_type": "cell", "repeat": rep, "fold": fold, "arm": arm,
                "train_images": len(train),
                "unique_train_patients": len({pat_of[i] for i in train}),
                "overlap_patients_train_test":
                    len({pat_of[i] for i in train} & {pat_of[i] for i in test}),
                "val_images": len(val),
                "unique_val_patients": len({pat_of[i] for i in val}),
                "test_images": len(test),
                "test_patients": len({pat_of[i] for i in test}),
                "test_set_identical_to_original_arm":
                    set(test) == set(cell_ids(orig, rep, fold, "test")),
                "val_set_identical_to_original_arm":
                    set(val) == set(cell_ids(orig, rep, fold, "val")),
                "train_subset_of_original_train": set(train) <= orig_train,
                "original_train_images": len(orig_train),
                "excluded_matched_subsample_images": len(excl),
                "target_train_images_matched_fold_counts": target,
                "train_images_minus_target": len(train) - target,
                "class_distribution_train": json.dumps(class_counts(train)),
                "notes": "train/val/test from splits_E2_arm*_matched.csv",
            })
        # seed2: train from manifest, val/test from original arm B (train_revision.py)
        s2 = seed2_manifest[(seed2_manifest["repeat"] == rep)
                            & (seed2_manifest.fold == fold)]
        train2 = s2.Image_id.tolist()
        val_b = cell_ids(sp["B"], rep, fold, "val")
        test_b = cell_ids(sp["B"], rep, fold, "test")
        mc_rows.append({
            "record_type": "cell", "repeat": rep, "fold": fold,
            "arm": "matchedB_seed2", "train_images": len(train2),
            "unique_train_patients": len({pat_of[i] for i in train2}),
            "overlap_patients_train_test":
                len({pat_of[i] for i in train2} & {pat_of[i] for i in test_b}),
            "val_images": len(val_b),
            "unique_val_patients": len({pat_of[i] for i in val_b}),
            "test_images": len(test_b),
            "test_patients": len({pat_of[i] for i in test_b}),
            "test_set_identical_to_original_arm": True,
            "val_set_identical_to_original_arm": True,
            "train_subset_of_original_train":
                set(train2) <= set(cell_ids(sp["B"], rep, fold, "train")),
            "original_train_images": len(cell_ids(sp["B"], rep, fold, "train")),
            "excluded_matched_subsample_images":
                len(cell_ids(sp["B"], rep, fold, "train")) - len(train2),
            "target_train_images_matched_fold_counts": target,
            "train_images_minus_target": len(train2) - target,
            "class_distribution_train": json.dumps(class_counts(train2)),
            "seed": int(s2.seed.iloc[0]),
            "train_overlap_images_with_matchedB":
                len(set(train2) & set(arms["matchedB"])),
            "notes": "train from manifests/matchedB_seed2_manifest.csv; "
                     "val/test from original splits_E2_armB.csv per "
                     "train_revision.py (identical sets to matchedB cell)",
        })
mc = pd.DataFrame(mc_rows)
# paired differences per cell
piv = mc.pivot_table(index=["repeat", "fold"], columns="arm",
                     values="train_images")
class_diff_max, class_diff_mean = [], []
for (rep, fold), g in mc.groupby(["repeat", "fold"]):
    ca = json.loads(g[g.arm == "matchedA"].class_distribution_train.iloc[0])
    cb = json.loads(g[g.arm == "matchedB"].class_distribution_train.iloc[0])
    d = [abs(ca[c] - cb[c]) for c in CLASSES]
    class_diff_max.append(max(d)); class_diff_mean.append(np.mean(d))
summary_mc = [
    ("matchedA train images per cell: mean [min, max]",
     f"{mc[mc.arm=='matchedA'].train_images.mean():.2f} "
     f"[{mc[mc.arm=='matchedA'].train_images.min()}, "
     f"{mc[mc.arm=='matchedA'].train_images.max()}]"),
    ("matchedB train images per cell: mean [min, max]",
     f"{mc[mc.arm=='matchedB'].train_images.mean():.2f} "
     f"[{mc[mc.arm=='matchedB'].train_images.min()}, "
     f"{mc[mc.arm=='matchedB'].train_images.max()}]"),
    ("matchedB_seed2 train images per cell: mean [min, max]",
     f"{mc[mc.arm=='matchedB_seed2'].train_images.mean():.2f} "
     f"[{mc[mc.arm=='matchedB_seed2'].train_images.min()}, "
     f"{mc[mc.arm=='matchedB_seed2'].train_images.max()}]"),
    ("max |matchedA - matchedB| train images across 25 cells",
     int((piv.matchedA - piv.matchedB).abs().max())),
    ("max |matchedB_seed2 - matchedB| train images across 25 cells",
     int((piv.matchedB_seed2 - piv.matchedB).abs().max())),
    ("cells where train count != matched_fold_counts target",
     int((mc.train_images_minus_target != 0).sum())),
    ("matchedA unique train patients mean [min, max]",
     f"{mc[mc.arm=='matchedA'].unique_train_patients.mean():.1f} "
     f"[{mc[mc.arm=='matchedA'].unique_train_patients.min()}, "
     f"{mc[mc.arm=='matchedA'].unique_train_patients.max()}]"),
    ("matchedB unique train patients mean [min, max]",
     f"{mc[mc.arm=='matchedB'].unique_train_patients.mean():.1f} "
     f"[{mc[mc.arm=='matchedB'].unique_train_patients.min()}, "
     f"{mc[mc.arm=='matchedB'].unique_train_patients.max()}]"),
    ("matchedA train-test patient overlap per cell (must be 0)",
     f"max {mc[mc.arm=='matchedA'].overlap_patients_train_test.max()}"),
    ("matchedB train-test patient overlap mean [min, max]",
     f"{mc[mc.arm=='matchedB'].overlap_patients_train_test.mean():.1f} "
     f"[{mc[mc.arm=='matchedB'].overlap_patients_train_test.min()}, "
     f"{mc[mc.arm=='matchedB'].overlap_patients_train_test.max()}]"),
    ("max per-class |matchedA - matchedB| train count, mean over cells",
     round(float(np.mean(class_diff_max)), 2)),
    ("max per-class |matchedA - matchedB| train count, worst cell",
     int(np.max(class_diff_max))),
    ("test set identical to original arm in all cells (A/B/seed2)",
     bool(mc.test_set_identical_to_original_arm.all())),
    ("val set identical to original arm in all cells (A/B/seed2)",
     bool(mc.val_set_identical_to_original_arm.all())),
    ("matchedA vs matchedB test sets identical to each other",
     "No - different protocols (patient-independent vs image-random); "
     "test sets are fixed within arm vs the frozen splits"),
    ("class counts exactly matched between arms",
     "No - total image count matched exactly; per-class counts differ "
     "(see class_distribution_train)"),
    ("unique patients matched between arms",
     "No - matchedA mean 265.4 vs matchedB mean 374.3 unique train patients; "
     "patient count/composition remains unmatched by design"),
    ("naming note",
     "manifests/matched_selection_manifest.csv + matching_diagnostics.csv "
     "describe a different, untrained design (matchedC random / matchedD "
     "class-matched subsample of arm B only, target = E2A count uncapped); "
     "the trained matchedA/matchedB use the frozen Phase 6.1 matched splits"),
]
for item, value in summary_mc:
    mc_rows.append({"record_type": "summary", "repeat": "", "fold": "",
                    "arm": "", "item": item, "value": value,
                    "notes": "summary over 25 cells unless stated"})
pd.DataFrame(mc_rows).to_csv(AUDIT / "matched_count_audit.csv", index=False)
print("matched count summary:", summary_mc[:6])

# --------------------------------------------------------- EfficientNet audit
train_src = (RINENG / "scripts" / "train_revision.py").read_text()
eff_rows = []


def eff(item, value, details, source="scripts/train_revision.py"):
    eff_rows.append({"record_type": "config", "item": item, "value": value,
                     "details": details, "source": source})


eff("architecture", "efficientnet_b0 (torchvision)",
    "arch='efficientnet_b0' branch in train_one(); classifier[1] replaced "
    "with Linear(in_features, 6)")
eff("pretrained weights", "EfficientNet_B0_Weights.IMAGENET1K_V1",
    "same ImageNet-1K pretraining family as ResNet-18 IMAGENET1K_V1 baseline")
eff("input", "Resize(224,224), ToTensor, ImageNet Normalize "
    "mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225]",
    "identical preprocessing to ResNet-18 pipeline; no augmentation")
eff("optimizer", "Adam lr=0.0003, batch_size=32",
    "hyperparameters carried over from ResNet-18 selected config, "
    "not re-tuned for EfficientNet-B0")
eff("lr schedule", "CosineAnnealingLR T_max=30", "")
eff("epochs / early stopping", "max 30 epochs, patience 5",
    "best inner-val macro-F1 checkpoint restored; strict improvement >1e-6")
eff("class weights", "normalized balanced w_c = N/(C*n_c)",
    "computed from each cell's training partition; CrossEntropyLoss weight")
eff("splits", "original splits_E2_armA.csv (E2A) / splits_E2_armB.csv (E2B)",
    "unmatched original splits, NOT the matched splits; test sets verified "
    "identical to manifest for all 50 files")
for arm, exp in [("effnet_E2A", "E2A"), ("effnet_E2B", "E2B")]:
    seeds = seed_table[seed_table.experiment == exp].sort_values(
        ["repeat", "fold"]).training_seed.tolist()
    eff(f"{arm} training seeds", f"{len(seeds)} seeds from seed_table.csv "
        f"experiment={exp}", f"seeds={seeds}",
        "phase6_1_training_readiness/splits/seed_table.csv")
    eff(f"{arm} prediction coverage", "25/25 files",
        "each repeat pooled OOF = 1,710 unique images; prob rows sum to 1; "
        "Patient_id agrees with merged dataset", SRC[arm])
    log = pd.read_csv(RES / f"effnet/out/{arm}/{arm}_run_log.csv")
    frame = sp["A"] if exp == "E2A" else sp["B"]
    split_n = [len(cell_ids(frame, r, f, "train"))
               for r in range(1, 6) for f in range(1, 6)]
    eff(f"{arm} n_train per cell",
        f"mean {log.n_train.mean():.1f} [{log.n_train.min()}, {log.n_train.max()}]",
        f"run log n_train == split-manifest train count in all 25 cells: "
        f"{log.sort_values(['repeat','fold']).n_train.tolist() == split_n}; "
        f"best_epoch range [{log.best_epoch.min()}, {log.best_epoch.max()}]",
        f"results/effnet/out/{arm}/{arm}_run_log.csv")
    eff_rows.append({"record_type": "metric", "item": f"{arm} macro-F1 "
                     "(repeat-averaged pooled OOF)",
                     "value": M[arm]["macro_f1_mean"],
                     "details": f"per-repeat {M[arm]['per_repeat']}",
                     "source": SRC[arm]})
    for i, c in enumerate(CLASSES):
        eff_rows.append({"record_type": "metric",
                         "item": f"{arm} {c} P/R/F1 (mean over repeats)",
                         "value": float(M[arm]["f1_mean"][i]),
                         "details": f"P={M[arm]['precision_mean'][i]:.4f} "
                                    f"R={M[arm]['recall_mean'][i]:.4f} "
                                    f"support={int(M[arm]['support'][i])}",
                         "source": SRC[arm]})
eff_rows.append({"record_type": "metric", "item": "contrast effnet E2B - E2A",
                 "value": M["effnet_E2B"]["macro_f1_mean"]
                 - M["effnet_E2A"]["macro_f1_mean"],
                 "details": f"95% CI {boot_effnet['delta']} ({BOOT_NOTE}; "
                            "seed 20271002)",
                 "source": SRC["effnet_E2A"] + " + " + SRC["effnet_E2B"]})
eff("code checks (string presence in train_revision.py)",
    "; ".join(f"{s}: {s in train_src}" for s in
              ["efficientnet_b0", "EfficientNet_B0_Weights.IMAGENET1K_V1",
               "Resize((224, 224))", "CosineAnnealingLR"]),
    "independent grep-style verification of config claims")
pd.DataFrame(eff_rows).to_csv(AUDIT / "efficientnet_audit.csv", index=False)

# ------------------------------------------------------------- device audit
dev_rows = []
for rep in range(1, 6):
    for fold in range(1, 6):
        cell = dev_manifest[(dev_manifest["repeat"] == rep)
                            & (dev_manifest.fold == fold)]
        parts = {p: cell[cell.partition == p] for p in ("train", "val", "test")}
        pats = {p: set(parts[p].Patient_id) for p in parts}
        dev_rows.append({
            "record_type": "cell", "repeat": rep, "fold": fold,
            "train_images": len(parts["train"]),
            "train_patients": len(pats["train"]),
            "val_images": len(parts["val"]), "val_patients": len(pats["val"]),
            "test_images": len(parts["test"]),
            "test_patients": len(pats["test"]),
            "patient_overlap_train_test": len(pats["train"] & pats["test"]),
            "patient_overlap_train_val": len(pats["train"] & pats["val"]),
            "patient_overlap_val_test": len(pats["val"] & pats["test"]),
            "train_device_counts": json.dumps(
                parts["train"].device_label.value_counts().to_dict()),
            "test_device_counts": json.dumps(
                parts["test"].device_label.value_counts().to_dict()),
            "P_101_partition": parts["train"].query(
                "Patient_id=='P_101'").shape[0] and "train" or
                (parts["val"].query("Patient_id=='P_101'").shape[0]
                 and "val" or "test"),
            "item": "", "value": "", "details": "",
        })
dev_cells = pd.DataFrame(dev_rows)
# P_101 detail
p101 = dev_manifest[dev_manifest.Patient_id == "P_101"].drop_duplicates("Image_id")
# sensitivity: device metrics excluding P_101 images
dev_excl = {r: pooled["device"][r][pooled["device"][r].Patient_id != "P_101"]
            .reset_index(drop=True) for r in range(1, 6)}
# summarise() assumes support from cm; works on subset (1706 images/repeat)
dev_excl_summ = summarise(dev_excl, 3)
pixels_note = (
    "train_revision.py DS.__getitem__: Image.open(path).convert('RGB') then "
    "Resize/ToTensor/Normalize only; labels from device_label; no EXIF, "
    "metadata, filename, date or diagnosis features enter the model "
    "(filename used only to locate the image file). Input modality is "
    "pixels only; this does not exclude pixel-borne cues (e.g. borders/"
    "compression) in the preprocessed images.")
dev_summary = [
    ("patient overlap train/test, all 25 cells",
     f"max {dev_cells.patient_overlap_train_test.max()} "
     f"(train/val max {dev_cells.patient_overlap_train_val.max()}, "
     f"val/test max {dev_cells.patient_overlap_val_test.max()})",
     "patient-independent split integrity verified from manifest"),
    ("device image counts (full dataset)",
     json.dumps(pd.Series(device_of.values()).value_counts().to_dict()),
     "image-level device_label"),
    ("device patient counts (patient_device, majority)",
     json.dumps(dev_manifest.drop_duplicates('Patient_id')
                .patient_device.value_counts().to_dict()),
     "416 patients; P_101 assigned SM-A505F"),
    ("P_101 handling",
     f"{len(p101)} images: {p101.device_label.value_counts().to_dict()}; "
     f"patient_device={p101.patient_device.iloc[0]}",
     "training/eval label is per-image device_label, so P_101's iPhone "
     "image is labelled iPhone 14 Pro Max while the patient is grouped/"
     "stratified as Samsung; all 4 images stay in one partition per cell"),
    ("pixels-only input check", "PASS (code inspection)", pixels_note),
    ("split construction",
     "StratifiedGroupKFold(5, shuffle, seed 20270400+repeat) on patients "
     "stratified by patient_device; inner val = 15% of training patients "
     "stratified by device (seed 20270500+rep*10+fold)",
     "scripts/make_manifests.py; training seed 20270600+rep*10+fold, "
     "ResNet-18 IMAGENET1K_V1, same config as diagnosis pipeline"),
    ("prediction coverage", "25/25 files",
     "per repeat pooled OOF 1,710 unique images; test sets identical to "
     "manifest; prob rows sum to 1"),
    ("macro-F1 (repeat-averaged)", dev["macro_f1_mean"],
     f"per-repeat {dev['per_repeat']}"),
    ("balanced accuracy", dev["balanced_accuracy_mean"], ""),
    ("accuracy", dev["accuracy_mean"], ""),
    ("majority baseline macro-F1", macro_f1_cm(cm_maj),
     f"always SM-A505F; accuracy {float((yt_all==0).mean()):.4f}; "
     "balanced accuracy 0.3333"),
    ("sensitivity excluding P_101: macro-F1", dev_excl_summ["macro_f1_mean"],
     "pooled OOF restricted to 1,706 images/repeat (P_101's 4 images "
     "removed at evaluation only; models were trained with P_101 in "
     "whichever partition the manifest assigned)"),
    ("sensitivity excluding P_101: balanced accuracy",
     dev_excl_summ["balanced_accuracy_mean"], ""),
]
for i, dname in enumerate(DEVICES):
    dev_summary.append((f"{dname} precision/recall/F1 (mean over repeats)",
                        float(dev["f1_mean"][i]),
                        f"P={dev['precision_mean'][i]:.4f} "
                        f"R={dev['recall_mean'][i]:.4f} "
                        f"support={int(dev['support'][i])} images/repeat"))
for i, tc in enumerate(DEVICES):
    for j, pc in enumerate(DEVICES):
        dev_summary.append((f"confusion true={tc} pred={pc}",
                            float(dev["mean_row_normalized"][i, j]),
                            f"mean row-normalized; pooled count over 5 "
                            f"repeats = {int(dev['pooled_counts'][i, j])}"))
for item, value, details in dev_summary:
    dev_rows.append({"record_type": "summary", "repeat": "", "fold": "",
                     "item": item, "value": value, "details": details})
pd.DataFrame(dev_rows).to_csv(AUDIT / "device_prediction_audit.csv", index=False)

# ------------------------------------------------------------ Samsung audit
sam_rows = []


def sam(item, value, details, source=""):
    sam_rows.append({"item": item, "value": value, "details": details,
                     "source": source})


sam("inclusion criteria", "device_label == 'SM-A505F' (image level)",
    "frozen E2A/E2B OOF predictions restricted to Samsung images; "
    "no retraining", "splits_E2_armA.csv device_label")
sam("images", len(sam_ids), "claim 1569")
sam("patients with Samsung images", len(sam_patients),
    "claim 364 = 363 Samsung-only patients + P_101")
sam("P_101 contribution",
    f"{sum(1 for i in sam_ids if pat_of[i] == 'P_101')} Samsung images "
    "included; 1 iPhone image excluded", "")
sam_df = merged[merged.Image_id.isin(sam_ids)]
for c in CLASSES:
    sub = sam_df[sam_df.Diagnosis == c]
    sam(f"class distribution: {c}", len(sub),
        f"images; {sub.Patient_id.nunique()} patients")
for arm in ("E2A", "E2B"):
    sam(f"{arm} macro-F1 (Samsung only, repeat-averaged)",
        sam_summ[arm]["macro_f1_mean"],
        f"per-repeat {sam_summ[arm]['per_repeat']}; "
        f"bootstrap 95% CI {boot_samsung['a' if arm=='E2A' else 'b']}",
        SRC[f"frozen_{arm}"])
    for i, c in enumerate(CLASSES):
        sam(f"{arm} {c} P/R/F1 (mean over repeats)",
            float(sam_summ[arm]["f1_mean"][i]),
            f"P={sam_summ[arm]['precision_mean'][i]:.4f} "
            f"R={sam_summ[arm]['recall_mean'][i]:.4f} "
            f"support={int(sam_summ[arm]['support'][i])}")
sam("contrast E2B - E2A (Samsung only)",
    sam_summ["E2B"]["macro_f1_mean"] - sam_summ["E2A"]["macro_f1_mean"],
    f"claim 0.391; bootstrap 95% CI {boot_samsung['delta']} "
    f"({BOOT_NOTE}; seed 20261231; frame = 364 Samsung patients)")
sam("interpretation limit", "descriptive subgroup restriction",
    "models were trained on all devices; this restricts evaluation images "
    "only and does not remove device/date/site confounding from training")
pd.DataFrame(sam_rows).to_csv(AUDIT / "samsung_only_audit.csv", index=False)

print("\nWrote audit CSVs to", AUDIT)
print(json.dumps({
    "matchedA": M["matchedA"]["macro_f1_mean"],
    "matchedB": M["matchedB"]["macro_f1_mean"],
    "matchedB_seed2": M["matchedB_seed2"]["macro_f1_mean"],
    "matched_contrast": M["matchedB"]["macro_f1_mean"]
    - M["matchedA"]["macro_f1_mean"],
    "matched_ci": boot_matched["delta"],
    "effnet_E2A": M["effnet_E2A"]["macro_f1_mean"],
    "effnet_E2B": M["effnet_E2B"]["macro_f1_mean"],
    "effnet_contrast": M["effnet_E2B"]["macro_f1_mean"]
    - M["effnet_E2A"]["macro_f1_mean"],
    "effnet_ci": boot_effnet["delta"],
    "device_macro_f1": dev["macro_f1_mean"],
    "device_balacc": dev["balanced_accuracy_mean"],
    "majority_macro_f1": macro_f1_cm(cm_maj),
    "device_recalls": dev["recall_mean"].tolist(),
    "samsung_contrast": sam_summ["E2B"]["macro_f1_mean"]
    - sam_summ["E2A"]["macro_f1_mean"],
    "samsung_ci": boot_samsung["delta"],
    "seen_median": su_desc["seen"]["macro_f1_patient_level"]["median"],
    "unseen_median": su_desc["unseen"]["macro_f1_patient_level"]["median"],
    "frozen_E2A": M["frozen_E2A"]["macro_f1_mean"],
    "frozen_E2B": M["frozen_E2B"]["macro_f1_mean"],
    "theta3": M["frozen_E2B"]["macro_f1_mean"] - M["frozen_E2A"]["macro_f1_mean"],
}, indent=1))
