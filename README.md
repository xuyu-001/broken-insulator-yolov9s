# broken-insulator-yolov9s（YOLOv9s绝缘子破损检测）

本目录只保留 YOLOv9s 一种检测网络，支持检测、训练、评价和网络导出。默认检测已接入优化权重及八视图框融合。数据集、虚拟环境和历史训练过程不随包分发。

## 首次运行与检测

需要 Python 3.10 及以上。Windows 下用 VS Code 打开本目录，在终端运行：

```powershell
.\setup_environment.ps1
.\run_detection.ps1
```

安装脚本默认使用清华 PyPI 镜像。检测脚本自动选择 CUDA 或 CPU；本包未指定 CUDA 版 PyTorch，使用 GPU 前需自行安装与驱动匹配的版本。

把待检测图片放到 `input/images/`，检测结果在 `outputs/detection/run-时间/`，包括标框图片、YOLO 标签、`detections.json` 和 `inference_config.json`。目录附有 4 张样例图。也可双击 `run_detection.bat`。

默认使用 `weights/broken_insulator_yolov9s_optimized.pt`，输入尺寸 832，显示阈值 0.14。优化流程以 0.001 保留候选框，再做融合，最后按显示阈值筛选。0.14 只是当前显示默认值，未重新校准为优化版的最佳图像级阈值。

使用原始模型对照：

```powershell
.\run_detection.ps1 --profile baseline
```

基线配置为原始权重、640 输入、单视图、NMS IoU 0.6。指定自己的图片、权重或显示阈值：

```powershell
.\run_detection.ps1 --source .\input\images --conf 0.2
```

## 优化的核心

网络结构仍为 YOLOv9s。改动在权重和检测过程：

1. 将原始训练权重与一组 Sobol 参数微调后的权重按 75%:25% 插值，随包保存为优化权重。
2. 输入由 640 提高到 832。
3. 使用 1.0、0.92、0.83、0.75 四种尺度，每种做原图和水平翻转，共八个视图。
4. 将框映射回原图，按置信度加权融合，NMS IoU 为 0.45，融合 IoU 为 0.75。

配置在 `configs/optimized.json`，共享实现为 `scripts/optimization.py`。精度提高伴随明显计算开销，不能把整体提升归因于 Sobol 调参一项。

## 训练位置和步骤

数据集不包含在发布包中。先下载并转换：

```powershell
.\setup_data.ps1
```

数据来源为 ModelScope 的 `yxizhong/insulator_data`。脚本校验下载文件，保留 broken 框，统一成单类 `0: broken_insulator`，同时保留无破损框的负样本。

默认数据目录为 `datasets/broken_insulator_yolo/`。共 1,600 张图像：训练 1,167 张、验证 129 张、测试 304 张；测试集有 160 张破损图、144 张负样本图、226 个破损框。原始训练集按 seed 42 分出验证集，原始验证集作为测试集。

从预训练权重重新训练：

```powershell
.\run_training.ps1
```

训练入口为 `scripts/train.py`，默认初始化权重 `weights/yolov9s.pt`，100 轮上限、batch 8、640 输入、AdamW、lr0 0.003、seed 42，连续 5 轮验证集 mAP50–100 未改善会提前停止。训练结果在：

```text
experiments/runs/<运行名称>/
  weights/best.pt    验证集 mAP50–100 最好的权重
  weights/last.pt    最后一轮权重
  results.csv       每轮指标
  args.yaml         完整训练参数
  run_config.json   运行摘要
```

如果要按已选中的一组 Sobol 参数微调原始检测权重，可执行：

```powershell
.\run_training.ps1 --weights .\weights\broken_insulator_yolov9s_best.pt --epochs 100 --min-epochs 70 --patience 5 --lr0 0.0007954325169979226 --weight-decay 0.00018635605256688492 --mosaic 0.41148942708969116 --scale 0.2758296489715576 --lrf 0.1 --warmup-epochs 1 --close-mosaic 0 --name sobol-retrain
```

这组命令固定使用已选参数，不重新运行超参数搜索；至少训练 70 轮，上限 100 轮。新的训练结果受设备和运行环境影响，不保证复现历史分数。

训练后合成一份自己的优化权重：

```powershell
.\.venv\Scripts\python.exe .\scripts\average_weights.py --base .\weights\broken_insulator_yolov9s_best.pt --tuned .\experiments\runs\sobol-retrain\weights\best.pt --fraction 0.25 --output .\weights\my_optimized.pt
.\run_detection.ps1 --weights .\weights\my_optimized.pt
```

脚本会检查类别、参数形状并记录父权重哈希。新权重需要重新评价。

## 评价与已有结果

运行优化版及基线测试：

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py --profile optimized --split test --device auto --output .\reports\optimized.json
.\.venv\Scripts\python.exe .\scripts\evaluate.py --profile baseline --split test --device auto --output .\reports\baseline.json
```

评价默认候选置信度 0.001；图像级评价会在验证集选择阈值，再应用到测试集。加 `--skip-binary` 只评价检测框，速度更快。

mAP50–100 是 IoU 0.50、0.55、…、1.00 共 11 档 AP 的均值，为本项目自定义指标。标准指标 mAP50–95 同时保留。训练按验证集 mAP50–100 选择 best.pt。

2026-11-28 同机 RTX 4090 历史复测，同一 304 张测试图：

| 指标 | 原始版 | 优化版 |
|---|---:|---:|
| mAP50–100 | 0.46423 | 0.49161 |
| mAP50–95 | 0.51065 | 0.54078 |
| AP50 | 0.90893 | 0.92717 |
| Precision | 0.93941 | 0.92295 |
| Recall | 0.84071 | 0.87168 |
| AP100 | 0 | 0 |
| 处理时间，ms/图 | 2.92 | 21.47 |

mAP50–100 增加约 2.74 个百分点。处理时间是历史预处理、推理、后处理耗时之和，不含数据读取和启动；额外视图推理计入后处理。不是本机 CPU 测速。

原始记录在 `evidence/replay-summary.json`。2026-12-01 已用发布目录的代码和权重在 CPU 完整复测同一测试集：原始版 mAP50–100 为 0.464229，优化版为 0.491630；与历史结果一致，详见 `evidence/sync-verification-20261201.json`。训练入口也通过了 1 轮小样本试跑，该试跑只验证流程。

这些是单 seed 的探索性结果；探索期间反复查看过测试集，不能当成完全独立、无偏的确认性提升。还需要多种子和外部数据验证。优化版的图像级指标不能沿用基线数值。

## 权重和导出

| 文件 | 用途 |
|---|---|
| weights/broken_insulator_yolov9s_optimized.pt | 默认优化检测权重 |
| weights/broken_insulator_yolov9s_best.pt | 原始检测权重、微调起点和对照 |
| weights/yolov9s.pt | COCO 预训练初始化权重 |

三份均为同一 YOLOv9s 网络。哈希见 `weights/README.md` 和 `RELEASE_INFO.json`。

```powershell
.\.venv\Scripts\python.exe .\scripts\export_model.py --weights .\weights\broken_insulator_yolov9s_optimized.pt --imgsz 832
```

ONNX 导出只包含单次网络前向，不包含本包的八视图和融合逻辑。导出结果尚未做精度等价验证，不能直接声称具有完整优化流程的分数。

## 文件位置

| 位置 | 内容 |
|---|---|
| scripts/predict.py / run_detection.ps1 | 检测入口 |
| scripts/train.py / run_training.ps1 | 训练入口 |
| scripts/evaluate.py | 框指标及图像级评价 |
| scripts/optimization.py | 八视图与框融合 |
| scripts/average_weights.py | 权重插值 |
| configs/optimized.json | 优化检测配置 |
| weights/ | 三份 YOLOv9s 权重 |
| input/images/ | 检测输入 |
| outputs/detection/ | 检测输出 |
| experiments/runs/ | 本地训练输出 |
| evidence/ | 公开实验摘要 |

VS Code 的 F5 菜单可选择检测、训练或环境检查。默认路径按脚本所在项目目录定位，可移动整个文件夹；命令行显式传入的相对路径按当前终端目录解析。项目不包含盘符或服务器目录依赖。

## 数据与软件许可

数据由 ModelScope 单独下载；使用前核实数据来源及授权。项目依赖的许可说明见 `THIRD_PARTY_NOTICES.md`。代码继续沿用本仓库的 LICENSE，已有来源说明保留在 NOTICE.md。

## 分享缘起

代码编写、实验运行和结果整理主要由 AI 完成。出于个人兴趣分享这套过程，希望能给小型检测课题和毕业设计提供一些可借鉴的思路。

## 发布下载

GitHub Releases 和自建 Git Releases 保留各次发布版本，下载时请选择本次优化版标签，旧版数据仅作为历史记录。

- GitHub Releases：https://github.com/xuyu-001/broken-insulator-yolov9s/releases
- 自建 Git Releases：https://git.xuyu001.work/xuyu/broken-insulator-yolov9s/releases
