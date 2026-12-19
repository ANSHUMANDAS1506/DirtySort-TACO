---
license: mit
library_name: scikit-learn
pipeline_tag: image-classification
tags:
- multi-label-classification
- waste
- baseline
---

# DirtySort-TACO CPU Baseline

This is a deliberately small baseline for image-level material-presence prediction. It uses RGB histograms, a 16x16 grayscale spatial thumbnail, and simple texture/color statistics, followed by one-vs-rest logistic regression.

## Intended use

Use it as a reproducible floor for better vision models and as a smoke test for the released splits. It is not intended for production sorting or disposal decisions.

## Training and evaluation

Training uses only the train collection batches. Per-class decision thresholds are chosen on validation F1. Final metrics are computed once on held-out collection batches. Exact metrics from the released run are stored in `models/evaluation.json`.

## Limitations

The model has no object localization, limited semantic capacity, and will fail under distribution shift. Scores are not calibrated probabilities. `hazardous_other` is a residual category and does not establish that an item is hazardous.

