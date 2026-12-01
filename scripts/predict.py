from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

from optimization import BASELINE, CONFIG, OPTIMIZED, FusionPredictor, select_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_WEIGHTS = OPTIMIZED
DEFAULT_INPUT = PROJECT_ROOT / "input" / "images"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "detection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct broken-insulator detection.")
    parser.add_argument("--profile", choices=["optimized", "baseline"], default="optimized")
    parser.add_argument("--weights", type=Path, help="Override the profile's checkpoint.")
    parser.add_argument("--source", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--project", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--imgsz", type=int, help="Default: 832 optimized, 640 baseline.")
    parser.add_argument("--conf", type=float, default=CONFIG["display_conf"])
    parser.add_argument("--iou", type=float, help="Default: 0.45 optimized, 0.60 baseline.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default=f"run-{datetime.now():%Y%m%d-%H%M%S}")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    optimized = args.profile == "optimized"
    weights = (args.weights or (OPTIMIZED if optimized else BASELINE)).expanduser().resolve()
    imgsz = args.imgsz or (CONFIG["imgsz"] if optimized else 640)
    iou = args.iou if args.iou is not None else (CONFIG["nms_iou"] if optimized else 0.60)
    if not 0 <= args.conf <= 1 or not 0 < iou < 1 or imgsz < 32 or imgsz % 32:
        raise SystemExit("Invalid confidence, IoU, or image size (must be a positive multiple of 32).")
    source = args.source.expanduser().resolve()
    if not weights.exists():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if not source.exists():
        raise SystemExit(f"Input source not found: {source}")
    if source.is_dir() and not any(
        path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for path in source.iterdir()
        if path.is_file()
    ):
        raise SystemExit(
            f"No images found in {source}. Put JPG/PNG images in input/images or pass --source."
        )

    device = select_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        predictor=FusionPredictor if optimized else None,
        imgsz=imgsz,
        conf=args.conf,
        iou=iou,
        device=device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(args.project.expanduser().resolve()),
        name=args.name,
        exist_ok=False,
        verbose=True,
    )
    output_dir = Path(results[0].save_dir)
    detection_rows = []
    for result in results:
        result_path = Path(result.path).resolve()
        if source.is_dir():
            try:
                image_reference = result_path.relative_to(source).as_posix()
            except ValueError:
                image_reference = result_path.name
        else:
            image_reference = result_path.name
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = [round(float(value), 2) for value in box.xyxy[0].tolist()]
                boxes.append(
                    {
                        "class_id": int(box.cls.item()),
                        "class_name": result.names[int(box.cls.item())],
                        "confidence": round(float(box.conf.item()), 6),
                        "xyxy": xyxy,
                    }
                )
        detection_rows.append({"image": image_reference, "detections": boxes})
    (output_dir / "detections.json").write_text(
        json.dumps(detection_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "inference_config.json").write_text(
        json.dumps({"profile": args.profile, "checkpoint": weights.name, "imgsz": imgsz,
                    "display_conf": args.conf, "nms_iou": iou,
                    "views": 8 if optimized else 1,
                    "fusion_iou": CONFIG["fusion_iou"] if optimized else None}, indent=2),
        encoding="utf-8",
    )
    print(f"检测完成，共处理 {len(results)} 张图像。")
    print(f"输出目录：{output_dir}")
    print(f"检测明细：{output_dir / 'detections.json'}")


if __name__ == "__main__":
    main()
