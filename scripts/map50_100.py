"""Ultralytics detection evaluation at IoU 0.50–1.00, in steps of 0.05."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.metrics import DetMetrics, box_iou


MAP_KEY = "metrics/mAP50-100(B)"
AP100_KEY = "metrics/AP100(B)"
IOU_THRESHOLDS = tuple(percent / 100 for percent in range(50, 101, 5))


class Map100Metrics(DetMetrics):
    @property
    def keys(self):
        return [*super().keys, MAP_KEY, AP100_KEY]

    def mean_results(self):
        ap = self.box.all_ap
        standard, custom, exact = (ap[:, :10].mean(), ap.mean(), ap[:, -1].mean()) if len(ap) else (0.0, 0.0, 0.0)
        return [self.box.mp, self.box.mr, self.box.map50, standard, custom, exact]

    def class_result(self, i):
        p, r, ap50, custom = super().class_result(i)
        ap = self.box.all_ap[i]
        return p, r, ap50, ap[:10].mean(), custom, ap[-1]

    @property
    def fitness(self):
        return self.box.map


class Map100Validator(DetectionValidator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.iouv = torch.cat((self.iouv, self.iouv.new_tensor([1.0])))
        self.niou = self.iouv.numel()
        self.metrics = Map100Metrics()

    def get_desc(self):
        return super().get_desc() + f"{'mAP50-100':>11}{'AP100':>11}"

    def _process_batch(self, preds, batch):
        if not len(batch["cls"]) or not len(preds["cls"]):
            return {"tp": np.zeros((len(preds["cls"]), self.niou), dtype=bool)}
        true_boxes, pred_boxes = batch["bboxes"], preds["bboxes"]
        iou = box_iou(true_boxes, pred_boxes)
        # IoU=1 requires identical, positive-area boxes. Avoid float32 rounding up to 1.
        exact = (true_boxes[:, None] == pred_boxes).all(dim=-1)
        exact &= (true_boxes[:, 2:] > true_boxes[:, :2]).all(dim=1)[:, None]
        below_one = torch.nextafter(iou.new_tensor(1.0), iou.new_tensor(0.0))
        iou = torch.where(exact, 1.0, iou.clamp(max=below_one))
        return {"tp": self.match_predictions(preds["cls"], batch["cls"], iou).cpu().numpy()}


class Map100Trainer(DetectionTrainer):
    def get_validator(self):
        return Map100Validator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("--weights and --data must point to existing files")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    metrics = YOLO(str(args.weights)).val(
        validator=Map100Validator, data=str(args.data.resolve()), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=0, conf=0.001, iou=0.6, save_json=False, plots=False,
        project=str(args.output.parent), name=args.output.stem + "-eval", exist_ok=False,
    )
    result = {"split": args.split, "iou_thresholds": IOU_THRESHOLDS, "metrics": metrics.results_dict}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
