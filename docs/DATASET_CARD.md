---
license: mit
task_categories:
- multi-label-image-classification
- object-detection
- image-segmentation
tags:
- recycling
- litter
- waste
- computer-vision
pretty_name: DirtySort-TACO
size_categories:
- 1K<n<10K
---

# Dataset Card for DirtySort-TACO

## Summary

DirtySort-TACO refines the 1,500-image TACO dataset into eight material-oriented labels and supplies collection-batch-aware train, validation, and test splits. It preserves the original COCO boxes, masks, source category, image attribution fields, and source URLs.

## Motivation

The 60-category upstream taxonomy is highly imbalanced. This refinement supports material-level learning while making leakage-resistant evaluation the default.

## Data fields

`metadata.csv` contains image ID, path, collection batch, dimensions, source URLs, object count, eight binary material columns, a pipe-delimited label list, and split.

`annotations_refined.json` is COCO-compatible. Every annotation includes its original TACO category ID and name.

## Splits

Collection batches are assigned wholly to train, validation, or test. The preparation script searches deterministic candidate group splits and selects one in which every label occurs in all three partitions while minimizing prevalence drift.

## Provenance

Derived from [TACO](https://github.com/pedropro/TACO), created by Pedro F. Proenca and Pedro Simoes. The upstream repository is MIT licensed. Original source and attribution fields are retained.

## Known limitations

- Only 1,500 images; rare classes remain difficult.
- Material groups are inferred from upstream category names, not spectroscopy.
- `hazardous_other` combines semantically different residual categories and must not be interpreted as disposal guidance.
- Images are litter-centric, not representative of all household or industrial waste.
- Geographic, demographic, and device coverage is not documented well enough for safety-critical deployment.
- The image-level labels indicate presence, not quantity or recyclability.

## Responsible use

Do not use this dataset or its baseline for autonomous sorting, hazardous-waste handling, enforcement, or local disposal recommendations without new validation, local policy data, and human oversight.

