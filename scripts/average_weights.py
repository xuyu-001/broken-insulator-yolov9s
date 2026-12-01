"""Interpolate two compatible YOLOv9s checkpoints without overwriting either parent."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--tuned", required=True, type=Path)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be in [0, 1]")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Output already exists; select a new output path.")
    base, tuned = (YOLO(str(p)).model.to("cpu") for p in (args.base, args.tuned))
    if base.names != tuned.names:
        parser.error("Class definitions differ.")
    merged = copy.deepcopy(base).float()
    state, other = merged.state_dict(), tuned.state_dict()
    if state.keys() != other.keys() or any(state[k].shape != other[k].shape for k in state):
        parser.error("Checkpoint architectures differ.")
    for key, tensor in state.items():
        if tensor.is_floating_point():
            tensor.lerp_(other[key].float(), args.fraction)
        elif args.fraction >= 0.5:
            tensor.copy_(other[key])
    merged.load_state_dict(state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save({"model": merged.half(), "train_args": {"task": "detect"}}, handle)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as handle:
        json.dump({"base_sha256": digest(args.base), "tuned_sha256": digest(args.tuned),
                   "tuned_fraction": args.fraction, "output_sha256": digest(args.output)}, handle, indent=2)
    print(f"Averaged checkpoint: {args.output}")


if __name__ == "__main__":
    main()
