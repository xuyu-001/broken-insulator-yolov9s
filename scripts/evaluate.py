from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from map50_100 import IOU_THRESHOLDS, Map100Validator
from optimization import BASELINE, CONFIG, OPTIMIZED, FusionPredictor, FusionValidator, select_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "broken_insulator_yolo" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate box metrics and image-level broken-insulator recognition."
    )
    parser.add_argument("--profile", choices=["optimized", "baseline"], default="optimized")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "evaluation.json",
    )
    parser.add_argument("--skip-binary", action="store_true")
    return parser.parse_args()


def project_path(path: Path) -> str:
    resolved = path.resolve()
    return (
        resolved.relative_to(PROJECT_ROOT).as_posix()
        if resolved.is_relative_to(PROJECT_ROOT)
        else str(resolved)
    )


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = labels == 1
    negatives = labels == 0
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())
    if positive_count == 0 or negative_count == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty_like(sorted_scores, dtype=float)
    index = 0
    while index < len(sorted_scores):
        end = index + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[index:end] = average_rank
        index = end
    original_ranks = np.empty_like(ranks)
    original_ranks[order] = ranks
    return float(
        (original_ranks[positives].sum() - positive_count * (positive_count + 1) / 2)
        / (positive_count * negative_count)
    )


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    tn = int(np.sum((~predictions) & (labels == 0)))
    fn = int(np.sum((~predictions) & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_positive_rate": 1.0 - specificity,
        "accuracy": accuracy,
        "f1": f1,
    }


def score_images(
    model: YOLO,
    image_dir: Path,
    label_dir: Path,
    imgsz: int,
    device: str,
    optimized: bool = False,
) -> tuple[list[Path], np.ndarray, np.ndarray]:
    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    labels = np.array(
        [
            1
            if (label_dir / f"{path.stem}.txt").exists()
            and (label_dir / f"{path.stem}.txt").read_text(encoding="utf-8").strip()
            else 0
            for path in images
        ],
        dtype=int,
    )
    results = model.predict(
        source=[str(path) for path in images],
        predictor=FusionPredictor if optimized else None,
        imgsz=imgsz,
        device=device,
        conf=CONFIG["candidate_conf"] if optimized else 0.001,
        iou=CONFIG["nms_iou"] if optimized else 0.6,
        verbose=False,
        stream=True,
    )
    score_by_stem: dict[str, float] = {}
    for result in results:
        result_stem = Path(result.path).stem
        confidence = (
            float(result.boxes.conf.max().item())
            if result.boxes is not None and result.boxes.conf.numel()
            else 0.0
        )
        score_by_stem[result_stem] = confidence
    scores = np.array([score_by_stem.get(path.stem, 0.0) for path in images], dtype=float)
    return images, labels, scores


def main() -> None:
    args = parse_args()
    optimized = args.profile == "optimized"
    weights = (args.weights or (OPTIMIZED if optimized else BASELINE)).expanduser().resolve()
    args.imgsz = args.imgsz or (CONFIG["imgsz"] if optimized else 640)
    args.device = select_device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    data = args.data.expanduser().resolve()
    if not weights.exists():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if not data.exists():
        raise SystemExit(f"Dataset YAML not found: {data}")

    data_config = yaml.safe_load(data.read_text(encoding="utf-8"))
    dataset_root = Path(str(data_config.get("path", data.parent))).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (data.parent / dataset_root).resolve()

    model = YOLO(str(weights))
    metrics = model.val(
        validator=FusionValidator if optimized else Map100Validator,
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.output.expanduser().resolve().parent / "evaluation_runs"),
        name=args.split,
        exist_ok=False,
        plots=False,
        save_json=True,
        conf=CONFIG["candidate_conf"] if optimized else 0.001,
        iou=CONFIG["nms_iou"] if optimized else 0.6,
    )
    report: dict[str, object] = {
        "weights": project_path(weights),
        "profile": args.profile,
        "imgsz": args.imgsz,
        "views": 8 if optimized else 1,
        "fusion_iou": CONFIG["fusion_iou"] if optimized else None,
        "speed_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
        "data": project_path(data),
        "split": args.split,
        "iou_thresholds": IOU_THRESHOLDS,
        "box_metrics": {key: float(value) for key, value in metrics.results_dict.items()},
    }

    if not args.skip_binary:
        image_dir = dataset_root / str(data_config[args.split])
        label_dir = dataset_root / "labels" / args.split
        if not image_dir.exists():
            raise SystemExit(f"Evaluation image directory not found: {image_dir}")
        images, labels, scores = score_images(
            model, image_dir, label_dir, args.imgsz, args.device, optimized
        )

        thresholds = [round(value, 3) for value in np.linspace(0.01, 0.99, 99)]
        candidates = [threshold_metrics(labels, scores, threshold) for threshold in thresholds]
        if args.split == "test":
            val_image_dir = dataset_root / str(data_config["val"])
            val_label_dir = dataset_root / "labels" / "val"
            _, val_labels, val_scores = score_images(
                model, val_image_dir, val_label_dir, args.imgsz, args.device, optimized
            )
            val_candidates = [
                threshold_metrics(val_labels, val_scores, threshold) for threshold in thresholds
            ]
            selected = max(val_candidates, key=lambda item: (item["f1"], item["accuracy"]))
            applied = threshold_metrics(labels, scores, float(selected["threshold"]))
            threshold_source = "selected on val and applied once to test"
            report["threshold_selection"] = {
                "source": threshold_source,
                "selected_on_val": selected,
                "applied_to_test": applied,
            }
        else:
            applied = max(candidates, key=lambda item: (item["f1"], item["accuracy"]))
            report["threshold_selection"] = {
                "source": "selected and evaluated on val",
                "applied_to_val": applied,
            }
        report["binary_image_level"] = {
            "positive_images": int(labels.sum()),
            "negative_images": int((labels == 0).sum()),
            "auroc": auc_score(labels, scores),
            "selected_threshold_metrics": applied,
        }
        report["thresholds"] = candidates

        output_csv = args.output.parent / "binary_image_scores.csv"
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "label", "max_confidence"])
            for path, label, score in zip(images, labels, scores, strict=True):
                writer.writerow([path.name, label, score])

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "weights": report["weights"],
        "split": report["split"],
        "box_metrics": report["box_metrics"],
        "threshold_selection": report.get("threshold_selection"),
        "binary_image_level": report.get("binary_image_level"),
        "output": project_path(output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
