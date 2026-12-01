# YOLOv9s 权重

只包含同一 YOLOv9s 网络的三份权重。

| 文件 | 用途 |
|---|---|
| broken_insulator_yolov9s_optimized.pt | 默认优化检测：75% 基线 + 25% Sobol 微调权重；配合八视图832检测 |
| broken_insulator_yolov9s_best.pt | 原始100轮检测权重；基线及微调起点 |
| yolov9s.pt | COCO 预训练权重，重新训练的初始化 |

SHA-256：

```text
a5b457143d954ab73357f3531fdfd3c7f3a3ddef147ccfda57313af25b45dac8  broken_insulator_yolov9s_optimized.pt
3b25e6a20b521d7437b2a6f862a7c33536f191d9b141b96f763f12cb308c36a6  broken_insulator_yolov9s_best.pt
67731fc88bb6782fbb4f32703a2cac052acd65148b65c9e67161fe13536c2ffc  yolov9s.pt
```

默认优化权重已经合成，可直接检测。用 `scripts/average_weights.py` 可以合成自己的权重，但新的训练和权重必须重新评价。完整八视图流程位于 `scripts/optimization.py`，不在 .pt 或单网络 ONNX 中。
