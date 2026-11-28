from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_WEIGHTS = PROJECT_ROOT / "weights" / "broken_insulator_yolov9s_best.pt"
DEFAULT_INPUT = PROJECT_ROOT / "input" / "images"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "detection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct broken-insulator detection.")
    parser.add_argument("--weights", type=Path, default=FINAL_WEIGHTS)
    parser.add_argument("--source", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--project", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.14)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default=f"run-{datetime.now():%Y%m%d-%H%M%S}")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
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

    device = "0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(args.project.expanduser().resolve()),
        name=args.name,
        exist_ok=False,
        verbose=True,
    )
    output_dir = args.project.expanduser().resolve() / args.name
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
    print(f"检测完成，共处理 {len(results)} 张图像。")
    print(f"输出目录：{output_dir}")
    print(f"检测明细：{output_dir / 'detections.json'}")


if __name__ == "__main__":
    main()
