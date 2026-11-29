# broken-insulator-yolov9s（YOLOv9s绝缘子破损检测）

巡检照片里可能有完整的绝缘子，也可能有局部破损。这套单阶段检测器直接在原图上输出破损区域的边框，并用整张图中最高的框置信度决定是否提示复核。

**检测对象**　单类破损区域　·　**输入边长**　640 px　·　**随附权重**　seed 42

## 一处裂损怎样变成一次告警

训练和使用模型时，需要回答两个不同的问题。训练标注描述「裂损在哪一小块」，巡检复核需要知道「这张照片是否值得打开」。两者之间的转换决定了该用什么数据训练，以及该看哪一项指标。

1. **改训练目标。** 一张图可以既有绝缘子整串框，也有局部破损框。转换器按源类别名筛选，只把破损框重编号为类 0，坐标仍围住破损处。只有完整绝缘子的照片得到一个空标签文件，继续参加训练。这样模型既见到应该框住的局部，也见到外观相似但不应出框的瓷片。固定测试集有 144 张这样的负图，可以直接数出误报。[标签筛选与空标签](scripts/prepare_insulator_damage.py#L56)
2. **比较检测器。** 两种检测器在同一测试划分上各训练 100 轮，seed 均为 42。YOLOv8n 的框 mAP50 / mAP50–95 为 **0.88120 / 0.46932**，YOLOv9s 为 **0.90890 / 0.51065**。严格指标相差 4.13 个百分点。这里比较的是两套检测器在这个任务上的表现，实验没有把差值进一步拆到某一层。[检测器对照](results/comparison.json)
3. **把框聚合到图片。** 评估器先保留低至 0.001 的候选，经过 IoU 0.60 的 NMS 后取每张图最高的框分数，无框记 0。在 129 张验证图上遍历 0.01～0.99，取图像 F1 最大值，并列时优先准确率，得到 **0.14**。推理脚本已用这个阈值。例如一张图剩下分数 0.12、0.18 的两处候选，第二处会进入输出，这张图计一次告警。这个例子的分数只用于演示规则。[逐图打分](scripts/evaluate.py#L98) · [验证选阈值](scripts/evaluate.py#L185) · [单图推理](scripts/predict.py)

| 固定阈值 0.14，304 张测试图 | 提示复核 | 未提示 |
|---|---:|---:|
| 实际有破损，160 张 | 153 | 7 |
| 实际无破损，144 张 | 9 | 135 |

漏掉的是 7 张有破损的图，额外要查看的是 9 张无破损图。若一张图有三处破损、只检出一处，图像层面已经命中，另外两处仍会影响框召回。换航线时，可用当地验证图按可接受的漏报和误报数重新选阈值。[图像与框指标](results/test.json)

## 用一张照片运行

推荐 Python 3.11。在仓库根目录安装依赖，将命令中的图片路径换成自己的 JPG 或 PNG。输出目录里会同时生成标注图和包含像素坐标的 JSON。

```bash
python -m pip install -r requirements.txt
python scripts/predict.py --source photo.jpg --device cpu
```

## 数据与方法

原始数据包含 1,600 张图。转换时只保留破损框，同时保留无破损图片，用这些图片观察误报。原始测试划分保持固定，其余样本按 seed 42 分出验证集。[ModelScope 数据页](https://modelscope.cn/datasets/yxizhong/insulator_data)

| 划分 | 图像 | 含破损图 | 无破损图 | 破损框 |
|---|---:|---:|---:|---:|
| 训练 | 1,167 | 563 | 604 | 780 |
| 验证 | 129 | 62 | 67 | 87 |
| 测试 | 304 | 160 | 144 | 226 |

## 测试表现

| 评价对象 | 指标 | 结果 |
|---|---|---:|
| 破损框 | Precision / Recall | 0.9392 / 0.8407 |
| 破损框 | mAP50 / mAP50–95 | 0.90890 / 0.51065 |
| 整张图 | 灵敏度 / 特异度 | 0.95625 / 0.93750 |
| 整张图 | F1 / 正常图误报率 | 0.95031 / 0.06250 |

若一张图里有多处破损，只框出其中一处也会触发图像告警。这解释了为什么图像灵敏度会高于框召回率。[结果记录](results/test.json)

## 重做实验

将解压后的数据放在 `datasets/source/insulator_data/`，其下应能找到 `detect/images` 和 `detect/labels`。将官方 YOLOv9s 初始化权重放在 `weights/yolov9s.pt`。训练使用 AdamW、初始学习率 0.003、batch 8，共 100 轮。

```bash
python scripts/prepare_insulator_damage.py
python scripts/train.py --seed 42
python scripts/evaluate.py --weights weights/broken_insulator_yolov9s_best.pt --split test
```

最后一条命令复核随附权重。评估自己训练的模型时，将路径替换为该次运行的 `best.pt`。单种子成绩适用于这套数据。迁移时可先抽一批无破损图，重新确定可接受的误报率。[Ultralytics](https://github.com/ultralytics/ultralytics)

---

**分享缘起**　代码编写、实验运行和结果整理主要由 AI 完成。出于个人兴趣把过程留下来，希望能给正在做小型检测课题的人，一种从标注走到告警的做法。

## 发布下载

当前整理版提供完整代码包、仓库内随附的模型与结果，以及 SHA256 校验文件。

- [GitHub Releases](https://github.com/xuyu-001/broken-insulator-yolov9s/releases)
- [自建 Git Releases](https://git.xuyu001.work/xuyu/broken-insulator-yolov9s/releases)
