from __future__ import annotations

from pathlib import Path

import torch
import ultralytics

from optimization import OPTIMIZED, BASELINE, CONFIG


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = OPTIMIZED
DATA = PROJECT_ROOT / "datasets" / "broken_insulator_yolo" / "data.yaml"
INPUT = PROJECT_ROOT / "input" / "images"


def main() -> None:
    print(f"项目目录: {PROJECT_ROOT}")
    print(f"Python: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"最终权重: {MODEL.exists()} -> {MODEL}")
    print(f"对照权重: {BASELINE.exists()} -> {BASELINE}")
    print(f"默认检测: {CONFIG['imgsz']} 输入，八视图加权框融合")
    print(f"训练配置: {DATA.exists()} -> {DATA}")
    print(f"检测输入: {INPUT.exists()} -> {INPUT}")


if __name__ == "__main__":
    main()
