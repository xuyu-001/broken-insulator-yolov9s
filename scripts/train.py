from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "broken_insulator_yolo" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv9s for direct broken-insulator detection."
    )
    parser.add_argument(
        "--model",
        choices=["yolov9s"],
        default="yolov9s",
    )
    parser.add_argument("--weights", type=Path, help="Explicit .pt checkpoint.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.003)
    parser.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="-1 selects 8 workers on CUDA and 0 on CPU.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto selects CUDA device 0 when available, otherwise CPU.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--name", help="Optional unique run name.")
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "runs",
        help="Training output root.",
    )
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Use the architecture YAML when an offline pretrained checkpoint is unavailable.",
    )
    return parser.parse_args()


def resolve_model_source(args: argparse.Namespace) -> str:
    if args.weights:
        weights = args.weights.expanduser().resolve()
        if not weights.exists():
            raise SystemExit(f"Checkpoint not found: {weights}")
        return str(weights)

    local_weights = PROJECT_ROOT / "weights" / f"{args.model}.pt"
    if local_weights.exists():
        return str(local_weights)
    if args.random_init:
        return f"{args.model}.yaml"
    raise SystemExit(
        f"Pretrained checkpoint not found: {local_weights}. "
        "Download it from ModelScope or pass --random-init for a smoke test."
    )


def project_path(path: Path) -> str:
    resolved = path.resolve()
    return (
        resolved.relative_to(PROJECT_ROOT).as_posix()
        if resolved.is_relative_to(PROJECT_ROOT)
        else str(resolved)
    )


def main() -> None:
    args = parse_args()
    data = args.data.expanduser().resolve()
    if not data.exists():
        raise SystemExit(f"Dataset YAML not found: {data}")
    if not 0.0 < args.fraction <= 1.0:
        raise SystemExit("--fraction must be in (0, 1]")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.name or f"{args.model}-seed{args.seed}-{timestamp}"
    project_dir = args.project.expanduser().resolve()
    model_source = resolve_model_source(args)
    model = YOLO(model_source)
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    workers = args.workers
    if workers < 0:
        workers = 8 if device != "cpu" else 0

    results = model.train(
        data=str(data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=workers,
        device=device,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=args.lr0,
        cos_lr=True,
        amp=True,
        fraction=args.fraction,
        project=str(project_dir),
        name=run_name,
        exist_ok=False,
        pretrained=not args.random_init,
        val=True,
        plots=True,
        save=True,
        save_period=-1,
        cache=False,
        mosaic=0.5,
        close_mosaic=10,
        translate=0.10,
        scale=0.30,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        hsv_h=0.015,
        hsv_s=0.50,
        hsv_v=0.30,
        erasing=0.0,
        mixup=0.0,
        copy_paste=0.0,
        verbose=True,
    )

    run_dir = Path(results.save_dir)
    config = {
        "model_source": project_path(Path(model_source)),
        "data": project_path(data),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "workers": workers,
        "device": device,
        "seed": args.seed,
        "fraction": args.fraction,
        "run_name": run_name,
        "run_dir": project_path(run_dir),
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Training output: {run_dir}")


if __name__ == "__main__":
    main()
