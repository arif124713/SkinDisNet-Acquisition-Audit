# SkinDisNet Acquisition Audit — Reproducibility Package

Code and aggregate results for the manuscript *"Acquisition-Related
Confounding in Clinical Dermatology Images: A Patient-Level Audit of
SkinDisNet"* (Results in Engineering, RINENG-D-26-28391; unpublished).

**Status: public repository** (cited in the manuscript at commit 43f2056).
Author metadata and final licence are still pending author confirmation;
contents may be updated before the manuscript is published. Licence and author
metadata require author confirmation before release (see `LICENSE_DRAFT.md`,
`CITATION.cff`). Tuning-stability outputs archived 2027-01-01 (zip verified
15/15, SHA-256 7845ab8b…; private Kaggle dataset `skindisnet-tuning-outputs`).

## Data
This repository contains **no patient images and no per-image EXIF data**.
The SkinDisNet dataset (version 2) must be obtained from Mendeley Data:
DOI [10.17632/yj3md44hxg.2](https://doi.org/10.17632/yj3md44hxg.2),
CC BY-NC 4.0. Descriptor: *Data in Brief* 2025;63:112239.
We analysed 1,710 original images / 416 patients; 11,970 augmented
derivatives excluded. GPS coordinate values were never extracted.

## Contents
- `scripts/` — revision training runner, manifest generation, analysis and
  independent metric recomputation (paths parameterised via
  `SKINDISNET_WORKSPACE` / `SKD_DATA` / `SKD_REV` environment variables).
- `configs/` — frozen pipeline configurations (ResNet-18, EfficientNet-B0).
- `results/aggregate/` — aggregate result tables only (no patient-level
  prediction files).
- `docs/` — methodology, reproducibility, data access, experiment status.

## Reproducibility scope
Aggregate results are exactly recomputable from saved predictions with the
included scripts; exact retraining is partially reproducible (design, seeds,
splits and configurations preserved; GPU nondeterminism and environment
differences mean bit-exact retraining is not promised). See
`docs/reproducibility.md`.

## Citation
Cite the dataset (Mendeley DOI above), the manuscript (once published), and
this repository release separately. See `CITATION.cff` (provisional).
