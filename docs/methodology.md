# Methodology summary
Patient-level audit of SkinDisNet: (θ1) device–diagnosis association
(Cramér's V, permutation test, patient bootstrap); (θ3) fixed ResNet-18
pipeline under patient-independent (E2A) vs image-random (E2B) protocols,
pooled OOF macro-F1, paired patient-cluster bootstrap (2,000 reps,
conditional on fixed predictions); revision sensitivities: matched
training-image count, EfficientNet-B0 replication, patient-independent
device prediction from pixels, hyperparameter-tuning stability audit
(5 candidates × 3 additional outer cells). θ3 is a protocol contrast,
not a causal patient-overlap effect. Canonical condition names: matchedA / matchedB / matchedB_seed2
(matchedC/matchedD in `scripts/make_manifests.py` denote a distinct,
untrained design — see `reproducibility.md` §6). Full detail: manuscript
Methods §2.
