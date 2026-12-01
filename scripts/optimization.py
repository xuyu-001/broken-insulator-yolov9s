"""Shared eight-view inference and validation for the released single-class model."""

import json
from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils import nms, ops
from ultralytics.utils.torch_utils import scale_img

from map50_100 import Map100Validator


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs" / "optimized.json").read_text(encoding="utf-8"))
BASELINE = ROOT / "weights" / "broken_insulator_yolov9s_best.pt"
OPTIMIZED = ROOT / CONFIG["weights"]


def select_device(device):
    return ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def fuse_boxes(views, threshold, max_det):
    """Match the experiment's confidence-weighted, single-class box fusion."""
    rows = [np.column_stack((view["bboxes"].cpu().numpy(), view["conf"].cpu().numpy()))
            for view in views]
    boxes = np.concatenate(rows)
    if not len(boxes):
        return views[0]
    order = np.argsort(-boxes[:, 4], kind="stable")
    centroids = np.empty((len(boxes), 4), dtype=np.float32)
    weighted = np.zeros_like(centroids)
    scores = np.zeros(len(boxes), dtype=np.float32)
    cluster_count = 0
    for row in boxes[order]:
        box, score = row[:4], row[4]
        existing = centroids[:cluster_count]
        intersection = (np.minimum(existing[:, 2:], box[2:]) -
                        np.maximum(existing[:, :2], box[:2])).clip(min=0).prod(axis=1)
        union = (existing[:, 2:] - existing[:, :2]).prod(axis=1) + (box[2:] - box[:2]).prod() - intersection
        ious = intersection / np.maximum(union, 1e-10)
        index = int(ious.argmax()) if cluster_count else 0
        if not cluster_count or ious[index] <= threshold:
            index = cluster_count
            cluster_count += 1
        weighted[index] += box * score
        scores[index] += score
        centroids[index] = weighted[index] / scores[index]
    keep = np.argsort(-scores[:cluster_count], kind="stable")[:max_det]
    template = views[0]["bboxes"]
    return {
        "bboxes": template.new_tensor(centroids[keep]),
        "conf": template.new_tensor(np.minimum(scores[keep] / len(views), 1)),
        "cls": template.new_zeros(len(keep)),
        "extra": template.new_zeros((len(keep), 0)),
    }


def extra_views(images, model, postprocess, stride, views):
    """Remove scale padding and reverse each view into the base input coordinates."""
    height, width = images.shape[-2:]
    for ratio, flip in views:
        transformed = images.flip((3,)) if flip else images
        inputs = scale_img(transformed, ratio=ratio, gs=int(stride))
        scaled_height, scaled_width = int(height * ratio), int(width * ratio)
        outputs = postprocess(model(inputs, augment=False))
        for output in outputs:
            boxes = output["bboxes"]
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            keep = ((centers[:, 0] >= 0) & (centers[:, 0] < scaled_width) &
                    (centers[:, 1] >= 0) & (centers[:, 1] < scaled_height))
            for key in output:
                output[key] = output[key][keep]
            boxes = output["bboxes"]
            boxes[:, [0, 2]] *= width / scaled_width
            boxes[:, [1, 3]] *= height / scaled_height
            if flip:
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        yield outputs


class FusionValidator(Map100Validator):
    def init_metrics(self, model):
        super().init_metrics(model)
        if self.nc != 1:
            raise ValueError("Optimized fusion supports the single-class broken-insulator dataset only.")
        self.inference_model = model

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self.images = batch["img"]
        return batch

    def postprocess(self, preds):
        process = super().postprocess
        detections = [process(preds)]
        detections.extend(extra_views(self.images, self.inference_model, process,
                                      self.stride, CONFIG["views"]))
        return [fuse_boxes(list(views), CONFIG["fusion_iou"], self.args.max_det)
                for views in zip(*detections)]


class FusionPredictor(DetectionPredictor):
    """Run the same view transforms and fusion for the normal image detection entry point."""
    def view_detections(self, preds):
        outputs = nms.non_max_suppression(
            preds, CONFIG["candidate_conf"], self.args.iou,
            self.args.classes, self.args.agnostic_nms, max_det=self.args.max_det,
            nc=0, end2end=False,
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]}
                for x in outputs]

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        if len(self.model.names) != 1:
            raise ValueError("Optimized fusion requires a single-class checkpoint.")
        detections = [self.view_detections(preds)]
        detections.extend(extra_views(img, self.model, self.view_detections,
                                      self.model.stride, CONFIG["views"]))
        merged = []
        for views in zip(*detections):
            output = fuse_boxes(list(views), CONFIG["fusion_iou"], self.args.max_det)
            keep = output["conf"] >= self.args.conf
            merged.append(torch.cat((output["bboxes"][keep], output["conf"][keep, None],
                                     output["cls"][keep, None]), dim=1))
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        return self.construct_results(merged, img, orig_imgs, **kwargs)
