# Experiment status (2027-01-01)
| Experiment | Result | Status |
|---|---|---|
| θ3 protocol contrast | 0.385 [0.331, 0.431] | Completed, verified |
| Matched-count | 0.400 [0.353, 0.434] | Completed, verified |
| EfficientNet-B0 | 0.373 [0.319, 0.421] | Completed (not re-tuned) |
| Device prediction | macro-F1 0.666 vs majority 0.319 | Completed, verified |
| Samsung stratum | 0.391 [0.333, 0.433] | Completed (evaluation restriction) |
| Seen/unseen 25 cells | medians 0.821 / 0.316 | Completed (descriptive) |
| Tuning stability | candidate 1 re-selected 3/3 cells | Completed 2027-01-01; outputs zip downloaded + verified 15/15 (SHA-256 7845ab8b148e70e4373d23b0aac8d7351d538abaa03433abe6bf83fea0f791a4), private Kaggle dataset `skindisnet-tuning-outputs` |
| Cross-device RQ5′ | — | Designed, not executed |
| External validation | — | Not performed (feasibility only) |

Canonical names: matchedA / matchedB / matchedB_seed2 (see
`reproducibility.md` §6). Code licence: MIT (`../LICENSE`); dataset
CC BY-NC 4.0 (Mendeley DOI 10.17632/yj3md44hxg.2) — see `data_access.md`.
