# DirtySort-TACO

DirtySort-TACO is a reproducible refinement of the [TACO litter dataset](https://github.com/pedropro/TACO) for practical material recognition in real-world waste scenes.

The project consolidates TACO's 60 sparse object categories into eight material-oriented labels, adds deterministic collection-batch-aware splits, and includes a lightweight multi-label baseline that can be trained on CPU.

## Why this refinement?

Real litter images contain overlapping, damaged, dirty, and partially hidden items. The original taxonomy is valuable but very sparse: many of its 60 categories have few annotations. Random image splits can also overstate generalization when images from the same collection batch appear in both training and test data.

DirtySort-TACO addresses those issues by providing:

- eight practical material groups;
- image-level multi-label metadata derived from the original COCO annotations;
- refined COCO annotations that retain boxes and segmentations;
- train/validation/test splits separated by collection batch;
- a compact, fully reproducible CPU baseline;
- explicit provenance, limitations, and intended-use documentation.

## Material groups

`glass`, `metal`, `paper_cardboard`, `plastic_flexible`, `plastic_foam`, `plastic_rigid`, `organic`, and `hazardous_other`.

`hazardous_other` is a conservative catch-all for batteries, cigarettes, shoes, ropes/strings, unlabeled litter, and other items that cannot safely be mapped to the main recyclable material groups. It is **not** a disposal recommendation.

## Repository layout

```text
data/
  annotations_refined.json  # generated COCO annotations
  metadata.csv              # generated image-level labels and splits
  images/                   # downloaded 640 px images (release artifact)
models/
  dirtysort_taco_baseline.joblib
  evaluation.json
  predictions.csv
scripts/
  download_images.py
  prepare_dataset.py
  train_baseline.py
docs/
  DATASET_CARD.md
  MODEL_CARD.md
```

## Reproduce

```bash
python scripts/download_images.py --annotations path/to/TACO/data/annotations.json --output data/images
python scripts/prepare_dataset.py --annotations path/to/TACO/data/annotations.json --output data
python scripts/train_baseline.py --data data --output models
```

Python dependencies are listed in `requirements.txt`.

Install the core dataset and training dependencies with:

```bash
python -m pip install -r requirements.txt
```

Optional dependency groups:

```bash
# Tests and linting
python -m pip install -r requirements-dev.txt

# Hugging Face and Kaggle publishing tools
python -m pip install -r requirements-publish.txt
```

## Evaluation policy

Splits are made at the `batch_*` directory level. The held-out test set must not be used for threshold tuning. Report macro and micro F1, label-ranking average precision, per-class average precision, and performance by collection batch when comparing models.

## Intended use

Suitable for education, benchmarking, dataset-quality research, and prototyping material-recognition systems. It is not suitable for autonomous recycling decisions, hazardous-waste handling, enforcement, or disposal advice without local rules and human review.

## Upstream attribution and license

TACO was created by Pedro F. Proenca and Pedro Simoes. Cite:

```bibtex
@article{taco2020,
  title={TACO: Trash Annotations in Context for Litter Detection},
  author={Proenca, Pedro F and Simoes, Pedro},
  journal={arXiv preprint arXiv:2003.06975},
  year={2020}
}
```

The upstream repository is distributed under the MIT License. This refinement's code is also MIT licensed. Original image attribution fields and source URLs are preserved in the refined annotations.

