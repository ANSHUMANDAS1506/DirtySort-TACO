"""Train a compact image-level multi-label material baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, f1_score, label_ranking_average_precision_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LABELS = [
    "glass", "metal", "paper_cardboard", "plastic_flexible",
    "plastic_foam", "plastic_rigid", "organic", "hazardous_other",
]


def feature_vector(path: Path) -> np.ndarray:
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        rgb = np.asarray(image.resize((128, 128)), dtype=np.float32) / 255.0
        hist = np.concatenate([
            np.histogram(rgb[:, :, channel], bins=16, range=(0, 1), density=True)[0]
            for channel in range(3)
        ])
        gray = np.asarray(image.convert("L").resize((16, 16)), dtype=np.float32).reshape(-1) / 255.0
        dx = np.abs(np.diff(gray.reshape(16, 16), axis=1))
        dy = np.abs(np.diff(gray.reshape(16, 16), axis=0))
        texture = np.array([dx.mean(), dx.std(), dy.mean(), dy.std()], dtype=np.float32)
        color_stats = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])
        return np.concatenate([hist, gray, texture, color_stats]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.data / "metadata.csv")
    missing = [name for name in frame.file_name if not (args.data / "images" / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images; run download_images.py first")
    print(f"Extracting features for {len(frame)} images")
    features = np.stack([feature_vector(args.data / "images" / name) for name in frame.file_name])
    targets = frame[LABELS].to_numpy(dtype=int)
    train = frame.split == "train"
    validation = frame.split == "validation"
    test = frame.split == "test"
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced", C=0.2))),
    ])
    model.fit(features[train], targets[train])

    # Tune one threshold per class on validation F1 only.
    validation_scores = model.predict_proba(features[validation])
    thresholds = []
    for index in range(len(LABELS)):
        candidates = np.linspace(0.10, 0.90, 33)
        scores = [f1_score(targets[validation, index], validation_scores[:, index] >= value, zero_division=0) for value in candidates]
        thresholds.append(float(candidates[int(np.argmax(scores))]))
    thresholds_array = np.asarray(thresholds)

    test_scores = model.predict_proba(features[test])
    test_predictions = (test_scores >= thresholds_array).astype(int)
    report = classification_report(targets[test], test_predictions, target_names=LABELS, output_dict=True, zero_division=0)
    per_class_ap = {
        label: float(average_precision_score(targets[test, index], test_scores[:, index]))
        for index, label in enumerate(LABELS)
    }
    evaluation = {
        "test_images": int(test.sum()),
        "macro_f1": float(f1_score(targets[test], test_predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets[test], test_predictions, average="micro", zero_division=0)),
        "label_ranking_average_precision": float(label_ranking_average_precision_score(targets[test], test_scores)),
        "per_class_average_precision": per_class_ap,
        "thresholds_tuned_on_validation": dict(zip(LABELS, thresholds)),
        "classification_report": report,
        "feature_description": "RGB histograms + 16x16 grayscale spatial thumbnail + simple texture/color statistics",
        "split_policy": "collection_batch held out",
    }
    joblib.dump({"pipeline": model, "labels": LABELS, "thresholds": thresholds}, args.output / "dirtysort_taco_baseline.joblib")
    (args.output / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    results = frame.loc[test, ["image_id", "file_name", "collection_batch", "labels"]].reset_index(drop=True)
    for index, label in enumerate(LABELS):
        results[f"score_{label}"] = test_scores[:, index]
        results[f"pred_{label}"] = test_predictions[:, index]
    results.to_csv(args.output / "predictions.csv", index=False)
    print(json.dumps({key: value for key, value in evaluation.items() if key not in {"classification_report"}}, indent=2))


if __name__ == "__main__":
    main()

