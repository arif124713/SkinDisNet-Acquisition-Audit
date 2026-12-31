# SkinDisNet Acquisition Audit — Reproducibility Package

Code and aggregate results for the manuscript *"Acquisition-Related
Confounding in Clinical Dermatology Images: A Patient-Level Audit of
SkinDisNet"* (submitted to *Results in Engineering*, manuscript
RINENG-D-26-28391; under revision, not yet published).

**Status: public repository** —
https://github.com/arif124713/SkinDisNet-Acquisition-Audit
The manuscript currently cites this repository at commit `43f2056`; that pin
will be refreshed to the final HEAD commit at submission. Contents may be
updated before the manuscript is published.

## Data availability (dataset — separate from this code)

This repository contains **no patient images and no per-image EXIF data**.
The SkinDisNet dataset (version 2) must be obtained separately from
Mendeley Data: DOI [10.17632/yj3md44hxg.2](https://doi.org/10.17632/yj3md44hxg.2),
licensed **CC BY-NC 4.0** by its creators. Descriptor: *Data in Brief*
2025;63:112239. We analysed 1,710 original images / 416 patients; 11,970
augmented derivatives were excluded. GPS coordinate values were never
extracted. See `docs/data_access.md`.

## Code availability (this repository)

- `scripts/` — revision training runner (`train_revision.py`), manifest
  generation (`make_manifests.py`), analysis (`analyze_revision.py`) and
  independent metric recomputation (`recompute_metrics.py`). Paths are
  configurable via command-line options / environment variables
  (`SKINDISNET_WORKSPACE`, `SKD_DATA`, `SKD_REV`, `SKD_OUT`); run any script
  with `--help`.
- `configs/` — frozen pipeline configurations (ResNet-18, EfficientNet-B0).
- `results/aggregate/` — aggregate result tables only (no patient-level
  prediction files).
- `docs/` — methodology, reproducibility, data access, experiment status.
- `supplementary/` — notes on the manuscript supplementary material.
- `CITATION.cff` — citation metadata for this repository (version 1.0.0).

## Reproducibility scope

Aggregate results are exactly recomputable from saved predictions with the
included scripts; exact retraining is only partially reproducible (design,
seeds, splits and configurations are documented/preserved as described in
`docs/reproducibility.md`; the frozen split/manifest files and per-image
merged table are not redistributed here, GPU nondeterminism and environment
differences mean bit-exact retraining is not promised, and end-to-end
reproduction from this repository alone is **not** claimed). Canonical
condition names are `matchedA` / `matchedB` / `matchedB_seed2`; see
`docs/reproducibility.md` §6 for the distinct, untrained `matchedC` /
`matchedD` design in `make_manifests.py`.

## Licence

The code in this repository is released under the **MIT License** — see
`LICENSE`. The MIT licence covers this repository's code only. Third-party
dependencies (e.g. PyTorch, torchvision, scikit-learn, pandas, NumPy, SciPy,
Pillow, piexif) remain under their own licences, and ImageNet-pretrained
weights are downloaded from torchvision and are not redistributed here. The
SkinDisNet dataset is **not** covered by this repository's MIT licence: it
remains under its creators' **CC BY-NC 4.0** licence (Mendeley Data,
DOI 10.17632/yj3md44hxg.2) and must be obtained and used under those terms.

## Citation

Cite the dataset (Mendeley DOI above), the manuscript (once published), and
this repository separately. See `CITATION.cff`.
