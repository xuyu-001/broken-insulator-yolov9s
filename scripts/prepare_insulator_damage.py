from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "datasets" / "source" / "insulator_data"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "broken_insulator_yolo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a direct damaged-insulator detection dataset from ModelScope insulator_data."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-classes",
        nargs="+",
        default=["broken"],
        help="Original annotation names to retain. Default: broken.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction carved from the original train split for validation.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["hardlink", "copy"],
        default="hardlink",
        help="Hardlink is compact on the same volume; copy is fully independent.",
    )
    return parser.parse_args()


def load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [names[key] for key in sorted(names, key=lambda value: int(value))]
    return [str(name) for name in names]


def collect_records(
    detect_root: Path,
    split: str,
    names: list[str],
    keep_classes: list[str],
) -> list[dict[str, object]]:
    image_dir = detect_root / "images" / split
    label_dir = detect_root / "labels" / split
    if not image_dir.exists() or not label_dir.exists():
        raise SystemExit(f"Missing source split: {image_dir} or {label_dir}")

    output_to_original = {
        output_index: names.index(name) for output_index, name in enumerate(keep_classes)
    }
    records: list[dict[str, object]] = []
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise SystemExit(f"Missing label for image: {image_path.name}")

        kept_lines: list[str] = []
        source_class_counts: Counter[str] = Counter()
        for line_number, raw_line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            parts = raw_line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise SystemExit(f"Invalid label line {label_path}:{line_number}")
            original_class = int(parts[0])
            if original_class < 0 or original_class >= len(names):
                raise SystemExit(f"Unknown class id {original_class}: {label_path}:{line_number}")
            source_class_counts[names[original_class]] += 1
            if original_class in output_to_original.values():
                output_class = next(
                    key for key, value in output_to_original.items() if value == original_class
                )
                values = [float(value) for value in parts[1:]]
                if any(value < 0.0 or value > 1.0 for value in values):
                    raise SystemExit(f"Out-of-range label: {label_path}:{line_number}")
                if values[2] <= 0.0 or values[3] <= 0.0:
                    raise SystemExit(f"Non-positive box size: {label_path}:{line_number}")
                kept_lines.append(
                    f"{output_class} {values[0]:.6f} {values[1]:.6f} "
                    f"{values[2]:.6f} {values[3]:.6f}"
                )

        records.append(
            {
                "image": image_path,
                "label_lines": kept_lines,
                "positive": bool(kept_lines),
                "source_class_counts": dict(source_class_counts),
            }
        )
    return records


def stratified_split(
    records: list[dict[str, object]], val_fraction: float, seed: int
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(seed)
    positives = [record for record in records if record["positive"]]
    negatives = [record for record in records if not record["positive"]]
    for group in (positives, negatives):
        rng.shuffle(group)

    val_positives = max(1, round(len(positives) * val_fraction)) if positives else 0
    val_negatives = max(1, round(len(negatives) * val_fraction)) if negatives else 0
    val_records = positives[:val_positives] + negatives[:val_negatives]
    train_records = positives[val_positives:] + negatives[val_negatives:]
    rng.shuffle(val_records)
    rng.shuffle(train_records)
    return train_records, val_records


def place_image(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if mode == "hardlink":
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def write_split(
    output: Path,
    split: str,
    records: list[dict[str, object]],
    copy_mode: str,
) -> dict[str, object]:
    image_dir = output / "images" / split
    label_dir = output / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    manifest_records: list[dict[str, object]] = []
    for record in records:
        source_image = Path(record["image"])
        destination_image = image_dir / source_image.name
        destination_label = label_dir / f"{source_image.stem}.txt"
        place_image(source_image, destination_image, copy_mode)
        destination_label.write_text(
            "\n".join(record["label_lines"]) + ("\n" if record["label_lines"] else ""),
            encoding="utf-8",
        )
        manifest_records.append(
            {
                "image": source_image.name,
                "positive": record["positive"],
                "boxes": len(record["label_lines"]),
                "source_classes": record["source_class_counts"],
            }
        )

    positives = sum(1 for record in records if record["positive"])
    boxes = sum(len(record["label_lines"]) for record in records)
    return {
        "images": len(records),
        "positive_images": positives,
        "negative_images": len(records) - positives,
        "boxes": boxes,
        "records": manifest_records,
    }


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    detect_root = source / "detect"
    data_yaml = detect_root / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(
            f"Source data not found at {source}. Run scripts/extract_insulator_data.py first."
        )
    if output.exists() and any(output.iterdir()):
        raise SystemExit(
            f"Output already exists and is not empty: {output}. "
            "Choose another --output path to avoid overwriting data."
        )
    if not 0.0 < args.val_fraction < 0.5:
        raise SystemExit("--val-fraction must be between 0 and 0.5")

    names = load_names(data_yaml)
    missing = [name for name in args.keep_classes if name not in names]
    if missing:
        raise SystemExit(f"Unknown kept classes: {missing}; source names={names}")

    original_train = collect_records(detect_root, "train", names, args.keep_classes)
    official_val = collect_records(detect_root, "val", names, args.keep_classes)
    train_records, val_records = stratified_split(original_train, args.val_fraction, args.seed)

    output.mkdir(parents=True, exist_ok=True)
    split_report = {
        "train": write_split(output, "train", train_records, args.copy_mode),
        "val": write_split(output, "val", val_records, args.copy_mode),
        "test": write_split(output, "test", official_val, args.copy_mode),
    }

    output_names = (
        ["broken_insulator"]
        if args.keep_classes == ["broken"]
        else [name.replace("-", "_") for name in args.keep_classes]
    )
    data = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(output_names)},
    }
    (output / "data.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    manifest = {
        "source": "ModelScope yxizhong/insulator_data",
        "source_url": "https://www.modelscope.cn/datasets/yxizhong/insulator_data",
        "source_data_yaml": (
            data_yaml.relative_to(PROJECT_ROOT).as_posix()
            if data_yaml.is_relative_to(PROJECT_ROOT)
            else "external/datasets/insulator_data/detect/data.yaml"
        ),
        "source_names": names,
        "kept_classes": args.keep_classes,
        "output_names": output_names,
        "seed": args.seed,
        "val_fraction_from_original_train": args.val_fraction,
        "split_policy": (
            "Original train is stratified into train/val by presence of kept classes; "
            "the original val split is retained unchanged as the independent test set."
        ),
        "copy_mode": args.copy_mode,
        "splits": split_report,
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        split: {
            key: value
            for key, value in report.items()
            if key in {"images", "positive_images", "negative_images", "boxes"}
        }
        for split, report in split_report.items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
