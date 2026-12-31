# Reproducibility Guide — Draft

**Study:** Acquisition-Related Confounding in Clinical Dermatology Images: A Patient-Level Audit of SkinDisNet (*Results in Engineering*, RINENG-D-26-28391)
**Draft date:** 2027-01-01 (Asia/Dhaka)
**Sources:** manuscript Methods (§2.1–§2.9, §3.7), `audit/FULL_REPORT_2027-01-01.md`, `protocol/REVISION_EXPERIMENT_PROTOCOL.md`, revision scripts (`scripts/train_revision.py`, `make_manifests.py`, `analyze_revision.py`), and the v1.1 package inventory (`SkinDisNet-Acquisition-Audit.zip`).
**Status labels:** **VERIFIED** = stated in manuscript/full report or inspected in artifacts · **NOT VERIFIED** = gap, assumption, or not independently re-executed for this guide. This guide was not executed end-to-end; no step below should be read as a fresh re-run.

> **Reproducibility in one paragraph.** The statistical results are reproducible from the frozen OOF predictions and aggregate files (independently recomputed: 220 rows, 0 mismatches — FULL_REPORT §A). Full retraining reproduction requires the original dataset, the frozen split/manifest files, and a GPU environment equivalent to the recorded Kaggle/Colab T4 sessions; exact bitwise reproduction of trained models is **not** claimed (hosted environment, GPU nondeterminism). The v1.1 package alone does **not** reproduce the revision experiments — it predates them (see repository audit §1.3).

---

## 1. Dataset download and version

1. Obtain SkinDisNet **version 2** from Mendeley Data, DOI **10.17632/yj3md44hxg.2**, under CC BY-NC 4.0. **VERIFIED** (manuscript §2.2/ref [20]; Mendeley record publicly checked 2027-01-01). Do not use version 1 (DOI …hxg.1, cited by the descriptor [19]); no v1→v2 changelog exists — provenance limitation (§2.2, §4.6).
2. Expected contents: 1,710 original ("Preprocessed") images (512×512), 416 patients, six diagnoses; 11,970 augmented derivatives (7 per original) — **exclude all augmented images** from every analysis and partition. Structured metadata: seven fields (folder, patient ID, image ID, age, sex, lesion location, diagnosis); no device/date/site/split fields.
3. Archive provenance: results join to `archive_2` only; `archive_1` must not be cited as analysed images (FULL_REPORT §D.4). **VERIFIED** as a project-record correction; the archive filenames/checksums themselves are in Supplementary Material §5 / project record — **NOT VERIFIED** in this guide (supplement DOCX not re-inspected here). A reproducer must record the downloaded file checksums and compare with SM §5 before proceeding; if they differ, stop — version mismatch invalidates downstream comparisons.
4. Class support to assert after download (images/patients): Eczema 466/115, Contact Dermatitis 477/110, Scabies 343/90, Tinea Corporis 275/68, Seborrheic Dermatitis 79/18, Atopic Dermatitis 70/15; images/patient 1–37, median 3, mean 4.11; 55 single-image patients (§3.1). **VERIFIED** as reported values.

## 2. Directory structure (expected by the code)

The executed code expects, in substance:

```text
<DATA>/                              # frozen input bundle (Kaggle private dataset in the original runs)
├── validated_merged_dataset.csv     # per-image merged audit table (EXCLUDED from public package — privacy)
├── Preprocessed/<Folder_name>/<FileName>   # original images only
└── splits/
    ├── seed_table.csv               # frozen training seeds per experiment/repeat/fold
    ├── splits_E2_armA.csv           # patient-independent partitions
    ├── splits_E2_armB.csv           # image-random partitions
    ├── splits_E2_armA_matched.csv   # matched-count partitions, Arm A
    └── splits_E2_armB_matched.csv   # matched-count partitions, Arm B
<REV>/                               # revision manifests
├── device_prediction_splits.csv
└── matchedB_seed2_manifest.csv
out/<experiment>/                    # predictions_<exp>_r<rep>_f<fold>.csv + run logs
```

- `train_revision.py` locates `<DATA>`/`<REV>` via env vars `SKD_DATA`/`SKD_REV` or by searching `/kaggle/input/**`; outputs to `/kaggle/working/out/<experiment>/`. **VERIFIED** by code inspection.
- `make_manifests.py` and `analyze_revision.py` hard-code `~/workspace/research/...` paths. **NOT VERIFIED** outside the original workspace; parameterise before public release.
- Public-package layout is specified in the repository audit §2. The merged table and frozen split files were excluded from v1.1 (privacy/licence); a public reproducer must therefore **regenerate** the merged table (§4) and splits (§6) from the downloaded dataset, then verify against the published aggregates/manifests. Whether split/manifest files will be published directly is an open author decision (repository audit §4) — that decision determines whether this section is "download" or "regenerate and compare".

## 3. Environment

Two distinct environments — do not conflate them (package `environment/`):

| | Local analysis | Model training (hosted) |
|---|---|---|
| Python | 3.11.18 | 3.13.16 (Kaggle record in `environment.yml`) |
| Key packages | pandas 2.2.3, NumPy 2.2.6, scikit-learn 1.9.0, SciPy 1.17.1, Pillow 13.0.0, piexif 1.1.3 | PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3, Pillow 13.0.0 |
| Hardware | CPU (audit/recomputation) | NVIDIA Tesla T4, CUDA 13.0 (Kaggle; device + matchedB-seed2 also Colab T4 — FULL_REPORT §I) |

- Install analysis env: `pip install -r environment/requirements.txt` under Python 3.11.18. **VERIFIED** as packaged; fresh-install success **NOT VERIFIED** here.
- Training env: the hosted Kaggle image cannot be recreated exactly from the package (v1.1 README, retained). Pin the versions above in a fresh environment; expect small numeric differences from GPU/library nondeterminism. Deterministic settings and recorded seeds were used (§2.5), but bitwise-identical retraining is **not** guaranteed and was not claimed.
- Compute actually consumed (FULL_REPORT §I): matched ~59 min, EfficientNet ~79 min, device ~40 min, matchedB-seed2 ~48 min, tuning 63.3 min (75 inner runs, 3,795.5 s), all T4-class. Budget accordingly; the original 50 E2 runs are additional.

## 4. Metadata extraction (EXIF)

1. For each of the 1,710 originals, read EXIF camera model + timestamp; join to structured metadata on image identifier. Expected: EXIF present in 1,710/1,710; join 1,710/1,710 (§2.3). **VERIFIED** as reported.
2. Devices by model string: Samsung Galaxy A50 (SM-A505F) 1,569 images; realme C25s 93; iPhone 14 Pro Max 48. Timestamps: 26 distinct dates, 2023-04-30 to 2024-06-22, perfectly nested within device (no date shared across devices).
3. **GPS:** tag fields detected in 48 iPhone records. Coordinate values must **not** be extracted, retained, or analysed (§2.3/§2.9). Any reproduction script that dumps full EXIF must explicitly drop GPS fields before writing output.
4. Irregularities (frozen rules, §2.2): patient P_101 has 3 Samsung + 1 iPhone images; six patients have conflicting ages; sex/diagnosis constant within patient. Assert these after extraction; a different count means a different dataset version or extraction bug.
5. Code: `scripts/metadata_extraction/audit_analysis.py` (v1.1 package). Input/output contracts in package `scripts/README.md`. **NOT VERIFIED** by re-execution in this guide.

## 5. Patient grouping

- Patient is the grouping/resampling unit throughout. Frames: 416 patients (classification, device–sex), 415 (primary device–diagnosis, P_101 excluded), 410 (primary device–age, six conflicting-age patients excluded) (§2.3).
- Mutually exclusive patient-device assignment: majority of patient's images (first-recorded gives identical assignment here); P_101 → Samsung. Counts: Samsung 364, realme 34, iPhone 18. Descriptive counts only — classification/device-stratified analyses keep per-image device labels, so P_101 contributes to both device groups there (Table 6 note). Mixing the two conventions is the easiest reproduction error; the package `data/README.md` documents both (`n_patients_mutually_exclusive` sums to 416; `n_patients_any_image` sums to 417).
- Patient-level prediction aggregation: argmax of mean per-image probability vector, ties by fixed class order (§2.6).

## 6. Split generation

- Design: 5 repeats × 5 folds per arm, matched split seeds across arms (§2.6). Arm A (E2A): stratified group K-fold on patient ID — no patient in more than one partition incl. validation (validation = first fold of an inner grouped split of training patients). Arm B (E2B): stratified K-fold on images ignoring patient; image-level inner validation; train↔test patient overlap 182–201 per fold by design.
- Each image in exactly one partition per (repeat, fold) cell; test evaluated once, after checkpoint selection, never for tuning.
- Code: `generate_splits.py` (v1.1) for original splits; `make_manifests.py` (revision) for matched selections + device splits. Seeds **VERIFIED** by code inspection: matched selection seed bases 20270100 (matchedC) / 20270200 (matchedD) / 20270300 (matchedD_seed2), +repeat×10+fold; device splits `StratifiedGroupKFold` random_state 20270400+repeat; device inner validation 15% of training patients stratified by device.
- **Naming trap — NOT VERIFIED mapping:** `make_manifests.py` conditions `matchedC/matchedD/matchedD_seed2` vs. manuscript/training conditions `matchedA/matchedB/matchedB_seed2`, and `train_revision.py` reads frozen `splits_E2_arm{A,B}_matched.csv` for matchedA/B but `matchedB_seed2_manifest.csv` (seed base 20270900 in the manifest file, per FULL_REPORT/protocol — note the manifest's recorded seeds are 20270911…, while `make_manifests.py` would generate 20270311…; the shipped manifest, not the script default, is authoritative). A reproducer must reconcile condition naming and use the shipped manifests/split files where available rather than regenerating blindly. This discrepancy should be documented in the release README before publication.
- Original split seeds / seed table: frozen `seed_table.csv` in the input bundle; values **NOT VERIFIED** here (file not in the public package). Without the seed table, exact split regeneration depends on `generate_splits.py` defaults — verify regenerated splits against published per-fold counts (Table 7: E2A train 1080.0 images/265.8 patients, val 288, test 342/83.2 patients; E2B train 1094.0/377.0, val 274, test 342/218.4, overlap 191.3) before training.

## 7. Training (fixed pipeline)

Identical for every run unless stated (§2.5, §2.8; protocol doc; `train_revision.py` inspected):

- Architecture: ResNet-18, torchvision `IMAGENET1K_V1` weights, 6-class head (3-class head for device prediction; EfficientNet-B0 `IMAGENET1K_V1` for the architecture replication, hyperparameters **not** re-tuned).
- Inputs: image tensors only — no EXIF/metadata features; IDs only for splitting/logging/aggregation. Resize 224×224, ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225), **no augmentation**. Loader indexes originals only.
- Loss: weighted cross-entropy, normalised balanced class weights `w_c = N/(C·n_c)` from the training partition only.
- Optimiser/schedule: Adam, lr 3×10⁻⁴, batch 32 (selected config, §10), cosine LR (T_max 30), max 30 epochs, early stopping on validation macro-F1, patience 5, strict improvement (>1×10⁻⁶ in code); best checkpoint retained.
- Seeds: frozen seed table per (experiment, repeat, fold); device runs seed 20270600+repeat×10+fold (code-inspected). Per-run hash verification of frozen inputs in the original sessions (§2.5).
- Outputs per run: `predictions_<exp>_r<rep>_f<fold>.csv` (Image_id, Patient_id, per-class probabilities) + run log (best epoch, best val F1, elapsed). Checkpoints not redistributed (~2.1 GB; hash registry in project record).

## 8. Evaluation and OOF construction

1. Pooled OOF: within each repeat, each arm predicts all 1,710 images exactly once; metrics on pooled predictions, repeat-averaged — never fold-averaged for headline values (§2.6). Assert exact coverage (1,710 unique Image_ids per repeat) before any metric (`analyze_revision.py` asserts this; §2.9).
2. Headline targets (full precision where reported): E2A macro-F1 0.3644185 [0.3324318, 0.3898840]; E2B 0.7496770 [0.6999907, 0.7809537]; θ₃ = 0.3852585 [0.3312406, 0.4306205]. Patient-level Δ macro-F1 0.349629 [0.298598, 0.396737]. F3 secondaries: Δ balanced accuracy 0.378 [0.323, 0.428]; Δ macro-F1 Scabies+Tinea 0.213 [0.174, 0.256]; remaining classes 0.443 [0.363, 0.502]. E3 device-stratified sensitivities per Table 6 (exploratory, no tests).
3. Macro-F1: fixed six-class denominator, zero-division = 0. No significance tests on image-level outputs (pseudoreplication).
4. Claim boundary for any reproduction report: θ₃ is a protocol contrast, not a pure patient-overlap effect; E2B 0.750 is the image-random protocol's reported score, not intrinsic model quality.

## 9. Statistics and bootstrap

- θ₁ (device–diagnosis): patient-level 6×3 table, n=415; χ²(10)=49.880496; permutation test 10,000 permutations, p=(b+1)/(B+1)=1.9998×10⁻⁴ (b=1); Cramér's V=0.245147, 95% CI [0.203, 0.319] patient bootstrap 10,000 replicates, seed 20261116. Secondaries (Holm family F1): device×sex χ²(2)=27.697, raw p=9.675×10⁻⁷, Holm p=1.935×10⁻⁶ (n=416); device×age Kruskal–Wallis H=20.837, raw/Holm p=2.988×10⁻⁵ (n=410). (§2.4, §3.2, Table 2 notes.)
- Model-experiment CIs: paired patient-cluster bootstrap, 2,000 replicates — resample 416 patients once per replicate, apply the same set to both arms, recompute each repeat from fixed OOF predictions, average across repeats; percentile intervals. Seeds 20261121–20261124 (headline 20261121; patient-level 20261122; P_101 sensitivity 20261124); revision contrasts seed 20271001 (matched) / 20271002 (EfficientNet) in `analyze_revision.py`. **VERIFIED** as reported/code-inspected. Note FULL_REPORT §C: θ₃ CI was not recomputed in the revision audit (Phase 10 seed not in artifacts) — frozen value preserved; bootstrap CIs otherwise reproduced bit-for-bit.
- F3 p-values are Monte Carlo bounds: raw p<0.001, Holm p<0.003 (floor 2/2001, 6/2001) — report as bounds, not exact values.
- Intervals are conditional on fixed OOF predictions; they exclude retraining variability and will be narrower than full-pipeline intervals (§2.7). A reproduction that retrains must not expect its point estimates to fall inside these CIs with 95% probability — training variance is additional.
- Support tiers: A ≥43 patients, B 16–42, C 1–15; no merging/imputation. E3 patient-level intervals use bootstrap, deviating from the SAP's literal Clopper–Pearson wording for the documented repeated-measures reason (§2.7) — reproduce the bootstrap, not Clopper–Pearson.

## 10. Revision sensitivity experiments

### 10.1 Matched training-image count (θ₃-matched)
Both arms subsampled to a common per-cell training-image target (mean 1,069.5/cell; 25 runs/arm; image-random arm re-drawn under a second seed, 25 runs). Targets/seeds in manifests; matching touches training partitions only. Targets: matchedA 0.355818, matchedB 0.756240, matchedB-seed2 0.756231 (identical at 3 dp — do not claim exact identity); contrast **0.400422 [0.353076, 0.433864]**. Matching equates image count only: unique training patients remain 265.4 vs 374.3, overlap 0 vs 189.7 (Table 7). Per-class counts are not exactly matched in the shipped design (FULL_REPORT §D.5 caveat) — reproduce from the shipped manifests, not from an idealised description. Naming/seed reconciliation: §6 trap above.

### 10.2 EfficientNet-B0 replication
Identical splits/preprocessing/config, `efficientnet_b0` IMAGENET1K_V1, no re-tuning (documented limitation). Targets: E2A 0.384425, E2B 0.757892, contrast **0.373467 [0.318757, 0.420774]**. Two architectures do not establish architecture-independence.

### 10.3 Device prediction (RQ2)
ResNet-18, 3-class device label from pixels only, patient-independent stratified group CV 5×5; inner validation 15% of training patients stratified by device; P_101 assigned Samsung (majority); exclusive counts 364/34/18. Targets: macro-F1 **0.665592** (per-repeat 0.639–0.690), balanced accuracy 0.694435, accuracy 0.924912; majority baseline macro-F1 0.319000 / accuracy 0.917544 / balanced accuracy 0.333333; recalls Samsung 0.959, realme 0.525, iPhone 0.600. Overlap 0/25 cells (FULL_REPORT §A). Interpretation boundary: signal present in pixels; does **not** show the diagnosis model uses device cues; date→device nesting is a metadata property, not a pixel model.

### 10.4 Hyperparameter-tuning audit
Original selection: 5-candidate grid, inner patient-grouped CV on E2A repeat-1 fold-1 training patients, mean inner macro-F1, pre-specified tie-break (SM Table S1); selected candidate 1 (Adam 3×10⁻⁴, bs 32), inner mean 0.387454. Stability audit: identical procedure on outer cells (1,2), (2,1), (3,1); inner `StratifiedGroupKFold` seeds 20270700+rep×10+fold; training seeds 20270800+rep×100+fold×10+k; 75 inner runs, T4, 3,795.5 s. Grid: (0) Adam 0.001/32, (1) Adam 0.0003/32, (2) Adam 0.001/64, (3) SGD 0.01/32, (4) SGD 0.003/32. Result: candidate 1 re-selected on all three cells (inner means 0.3868/0.3799/0.3865; runner-up candidate 3). Inner scores are selection scores, never performance results; audit is not nested CV. Raw: `results/tuning/hyperparameter_stability_results.csv`. **Gap:** original Phase 7 inner-split manifest was lost (ephemeral session; labelled local replica only, not in package) — the original selection fold cannot be regenerated bit-for-bit from public artifacts. **NOT VERIFIED** beyond the recorded scores.

### 10.5 Descriptive re-evaluations (no retraining)
Samsung-stratum contrast 0.391272 [0.333482, 0.433341] (evaluation restriction on existing OOF predictions; training still used all devices). Seen/unseen 25 cells: medians 0.820771 (training-overlapping) vs 0.316239 (unseen), descriptive/unmatched; "unseen" patients may appear in inner validation (8–16/cell). P_101-excluded θ₃ 0.385049 [0.331359, 0.424122], Δ −0.000209 vs primary.

## 11. Integrity checks (run before believing any reproduction)

1. Dataset: version 2 DOI, checksums vs SM §5, 1,710/416/6 counts, per-class support (§1), augmented images absent from loader.
2. EXIF: 1,710/1,710 present and joined; device counts 1569/93/48; 26 dates nested in device; P_101 and six conflicting-age patients present; GPS values absent from every output file.
3. Splits: per-cell partition counts vs Table 7; Arm A patient overlap = 0 in every cell (train/val/test); Arm B overlap 182–201; matched/device overlap assertions (device 0/25). Full-report benchmark: 0 exact duplicates, 0 leakage in E2A/matchedA/device 25/25 cells, complete OOF coverage in 8 conditions.
4. Predictions: 25 files per condition, pooled coverage 1,710 unique images per repeat, probabilities sum to 1 (tolerance), IDs join to labels without loss.
5. Metrics: recompute from raw OOF with `audit/recompute_metrics.py` pattern; benchmark 220-row recomputation, 0 mismatches, max |diff| vs rounded claims 0.00048.
6. Package: `MANIFEST.sha256` verification; `portable_verify.py` 14 checks (predictions vs frozen partitions/IDs/labels; checkpoint hashes where checkpoints exist).
7. Seeds logged for every resampling/training step; any seed not in §6/§9/§10 must be recorded as a deviation.

## 12. What is fully / partially / not reproducible

| Level | Items |
|---|---|
| **Fully reproducible** (from public dataset + released aggregates/code, CPU) | Dataset composition and EXIF device/date structure; θ₁ association and secondaries (given regenerated merged table); all aggregate result checking against frozen CSVs/JSON; bootstrap CIs from fixed OOF predictions where predictions + seeds are released (revision seeds in code; headline θ₃ CI seed documented but CI not recomputed in revision audit — treat as reproducible-in-principle, **NOT VERIFIED** by re-execution here). |
| **Partially reproducible** (GPU + dataset + manifests; numeric tolerance required) | E2A/E2B retraining and θ₃ point estimates; matched-count, EfficientNet-B0, device-prediction, tuning-stability runs. Expect close-but-not-identical values: hosted-environment differences, GPU nondeterminism, library version drift. Success criterion should be pre-declared (e.g. contrast direction/magnitude within a stated tolerance), not exact equality. |
| **Not reproducible from available artifacts** | Bitwise-identical checkpoints (not redistributed; hash registry only); original Phase 7 tuning inner-split manifest (lost; replica only); figure generation scripts (not preserved — figures + underlying data available); exact Kaggle session environment image; official-split overlap (split assignments never released — NOT TESTABLE, not a reproduction failure); near-duplicate exclusion definitively (FULL_REPORT §G.4); external validation (not performed; no suitable dataset identified in feasibility audit). |

## 13. Known gaps to close before public release

1. Reconcile matched-condition naming (`matchedC/D` vs `matchedA/B`) and matchedB-seed2 seed base (script 20270300 vs shipped manifest 20270900) in README/code. **NOT VERIFIED** which is authoritative beyond "shipped manifest wins".
2. Publish or regenerate-and-verify: seed table, original split files, merged-table generation script with GPS-drop guarantee.
3. Parameterise hard-coded paths in `make_manifests.py`/`analyze_revision.py`; test in a clean directory. **NOT VERIFIED.**
4. Update v1.1 package text that says matched/device/tuning were not executed; add revision code/results; regenerate manifest checksums.
5. Confirm supplementary SM §5 checksums and SM §§2–6 details against the final RiE supplement (this guide relies on manuscript cross-references to SM; supplement DOCX contents **NOT VERIFIED** here).
6. Kaggle tuning outputs archived 2027-01-01: `revision_tuning_outputs.zip` downloaded, verified 15/15 against `results/aggregate/hyperparameter_stability_results.csv` (SHA-256 7845ab8b…), saved as private Kaggle dataset `skindisnet-tuning-outputs`.
