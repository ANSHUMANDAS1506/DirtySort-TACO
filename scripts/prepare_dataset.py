"""Create a material-level TACO refinement with group-aware dataset splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


LABELS = [
    "glass",
    "metal",
    "paper_cardboard",
    "plastic_flexible",
    "plastic_foam",
    "plastic_rigid",
    "organic",
    "hazardous_other",
]


def material_for(name: str) -> str:
    lower = name.lower()
    if "glass" in lower:
        return "glass"
    if any(token in lower for token in ["aluminium", "metal", "can", "pop tab", "aerosol"]):
        return "metal"
    if any(token in lower for token in ["paper", "carton", "pizza box", "toilet tube"]):
        return "paper_cardboard"
    if any(token in lower for token in ["foam", "styrofoam"]):
        return "plastic_foam"
    if any(token in lower for token in ["film", "bag", "wrapper", "rings", "glooves"]):
        return "plastic_flexible"
    if any(token in lower for token in ["plastic", "tupperware", "tub", "squeezable tube", "straw"]):
        return "plastic_rigid"
    if "food waste" in lower:
        return "organic"
    return "hazardous_other"


def choose_split(rows: pd.DataFrame) -> np.ndarray:
    labels = rows[LABELS].to_numpy()
    groups = rows["collection_batch"].to_numpy()
    best: tuple[float, np.ndarray] | None = None
    for seed in range(1000, 1300):
        outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, hold_idx = next(outer.split(rows, labels, groups))
        hold = rows.iloc[hold_idx]
        inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 10000)
        val_rel, test_rel = next(inner.split(hold, hold[LABELS], hold["collection_batch"]))
        split = np.full(len(rows), "train", dtype=object)
        split[hold_idx[val_rel]] = "validation"
        split[hold_idx[test_rel]] = "test"
        global_rate = labels.mean(axis=0)
        score = 0.0
        valid = True
        for part in ["train", "validation", "test"]:
            part_labels = labels[split == part]
            if len(part_labels) == 0 or (part_labels.sum(axis=0) == 0).any():
                valid = False
                break
            score += np.abs(part_labels.mean(axis=0) - global_rate).mean()
        if valid and (best is None or score < best[0]):
            best = (score, split.copy())
    if best is None:
        raise RuntimeError("Could not create group-aware splits with all labels represented")
    return best[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.annotations.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)

    categories = {item["id"]: item for item in source["categories"]}
    category_map = {cid: LABELS.index(material_for(cat["name"])) for cid, cat in categories.items()}
    labels_by_image: dict[int, set[str]] = defaultdict(set)
    counts_by_image: dict[int, Counter[str]] = defaultdict(Counter)
    refined_annotations = []
    for annotation in source["annotations"]:
        label = LABELS[category_map[annotation["category_id"]]]
        labels_by_image[annotation["image_id"]].add(label)
        counts_by_image[annotation["image_id"]][label] += 1
        revised = dict(annotation)
        revised["category_id"] = LABELS.index(label) + 1
        revised["upstream_category_id"] = annotation["category_id"]
        revised["upstream_category_name"] = categories[annotation["category_id"]]["name"]
        refined_annotations.append(revised)

    rows = []
    for image in source["images"]:
        path = Path(image["file_name"])
        present = labels_by_image[image["id"]]
        row = {
            "image_id": image["id"],
            "file_name": image["file_name"],
            "collection_batch": path.parts[0],
            "width": image["width"],
            "height": image["height"],
            "source_url": image.get("flickr_url", ""),
            "source_url_640": image.get("flickr_640_url", ""),
            "num_objects": sum(counts_by_image[image["id"]].values()),
        }
        row.update({label: int(label in present) for label in LABELS})
        row["labels"] = "|".join(sorted(present))
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    frame["split"] = choose_split(frame)
    frame.to_csv(args.output / "metadata.csv", index=False)

    refined = {
        "info": {
            **source.get("info", {}),
            "description": "DirtySort-TACO: material-level refinement with collection-batch-aware splits",
            "version": "1.0.0",
            "upstream": "https://github.com/pedropro/TACO",
        },
        "licenses": source.get("licenses", []),
        "images": [
            {**image, "split": frame.loc[frame.image_id == image["id"], "split"].iloc[0]}
            for image in source["images"]
        ],
        "annotations": refined_annotations,
        "categories": [
            {"id": index + 1, "name": label, "supercategory": "material"}
            for index, label in enumerate(LABELS)
        ],
        "dirtysort": {
            "upstream_categories": source["categories"],
            "mapping": {
                str(cid): {"upstream": categories[cid]["name"], "material": LABELS[target]}
                for cid, target in category_map.items()
            },
            "split_unit": "collection_batch",
        },
    }
    (args.output / "annotations_refined.json").write_text(
        json.dumps(refined, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "images": len(frame),
        "annotations": len(refined_annotations),
        "collection_batches": int(frame.collection_batch.nunique()),
        "split_images": frame.split.value_counts().to_dict(),
        "split_batches": frame.groupby("split").collection_batch.nunique().to_dict(),
        "label_image_counts": {label: int(frame[label].sum()) for label in LABELS},
    }
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

