from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "broken_insulator_yolo" / "data.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a damaged-insulator YOLO dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "dataset_audit.json",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_dataset_root(data_path: Path, data: dict[str, object]) -> Path:
    value = Path(str(data.get("path", data_path.parent))).expanduser()
    if not value.is_absolute():
        value = (data_path.parent / value).resolve()
    return value


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = resolve_dataset_root(data_path, data)
    names = data.get("names", {})
    class_count = len(names)

    errors: list[str] = []
    warnings: list[str] = []
    split_reports: dict[str, dict[str, object]] = {}
    inventory: list[dict[str, object]] = []
    hash_to_splits: dict[str, list[str]] = {}

    for split in ("train", "val", "test"):
        image_dir = root / str(data[split])
        label_dir = root / "labels" / split
        if not image_dir.exists():
            errors.append(f"Missing image directory: {image_dir}")
            continue
        if not label_dir.exists():
            errors.append(f"Missing label directory: {label_dir}")
            continue

        images = sorted(
            path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        positives = 0
        boxes = 0
        areas: list[float] = []
        class_counts: Counter[int] = Counter()

        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                errors.append(f"Missing label: {label_path}")
                continue
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
                    image.verify()
            except Exception as exc:
                errors.append(f"Unreadable image {image_path}: {exc}")
                continue

            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                positives += 1
            image_boxes = 0
            for line_number, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"Bad label width {label_path}:{line_number}")
                    continue
                try:
                    class_id = int(parts[0])
                    x, y, w, h = (float(value) for value in parts[1:])
                except ValueError:
                    errors.append(f"Non-numeric label {label_path}:{line_number}")
                    continue
                if class_id < 0 or class_id >= class_count:
                    errors.append(f"Class id outside names {label_path}:{line_number}")
                if not all(0.0 <= value <= 1.0 for value in (x, y, w, h)):
                    errors.append(f"Coordinate outside [0,1] {label_path}:{line_number}")
                if w <= 0.0 or h <= 0.0:
                    errors.append(f"Non-positive width/height {label_path}:{line_number}")
                if x - w / 2 < -1e-6 or x + w / 2 > 1.000001:
                    errors.append(f"Box crosses image x boundary {label_path}:{line_number}")
                if y - h / 2 < -1e-6 or y + h / 2 > 1.000001:
                    errors.append(f"Box crosses image y boundary {label_path}:{line_number}")
                areas.append(w * height * h * width)
                class_counts[class_id] += 1
                image_boxes += 1

            boxes += image_boxes
            digest = sha256_file(image_path)
            hash_to_splits.setdefault(digest, []).append(split)
            inventory.append(
                {
                    "split": split,
                    "image": image_path.name,
                    "width": width,
                    "height": height,
                    "positive": bool(image_boxes),
                    "boxes": image_boxes,
                    "sha256": digest,
                }
            )

        equivalent_sizes = [math.sqrt(area) for area in areas]
        split_reports[split] = {
            "images": len(images),
            "positive_images": positives,
            "negative_images": len(images) - positives,
            "boxes": boxes,
            "class_counts": {str(key): value for key, value in sorted(class_counts.items())},
            "box_area_px_median": round(sorted(areas)[len(areas) // 2], 2) if areas else None,
            "equivalent_size_px_median": (
                round(sorted(equivalent_sizes)[len(equivalent_sizes) // 2], 2)
                if equivalent_sizes
                else None
            ),
        }

    duplicate_hashes = {digest: splits for digest, splits in hash_to_splits.items() if len(splits) > 1}
    cross_split_duplicates = {
        digest: splits
        for digest, splits in duplicate_hashes.items()
        if len(set(splits)) > 1
    }
    if duplicate_hashes:
        warnings.append(f"Exact duplicate images detected: {len(duplicate_hashes)} hashes")
    if cross_split_duplicates:
        errors.append(f"Exact image leakage across splits: {len(cross_split_duplicates)} hashes")

    report = {
        "data_yaml": data_path.relative_to(PROJECT_ROOT).as_posix()
        if data_path.is_relative_to(PROJECT_ROOT)
        else data_path.name,
        "dataset_root": root.relative_to(PROJECT_ROOT).as_posix()
        if root.is_relative_to(PROJECT_ROOT)
        else root.name,
        "classes": names,
        "splits": split_reports,
        "duplicate_image_hashes": len(duplicate_hashes),
        "cross_split_duplicate_hashes": len(cross_split_duplicates),
        "errors": errors,
        "warnings": warnings,
        "status": "pass" if not errors else "fail",
    }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    inventory_csv = output.parent / "dataset_image_inventory.csv"
    with inventory_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0].keys()) if inventory else [])
        if inventory:
            writer.writeheader()
            writer.writerows(inventory)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
