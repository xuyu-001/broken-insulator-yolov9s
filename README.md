# 绝缘子破损检测 · YOLOv9s

巡检照片里可能有完整的绝缘子，也可能有局部破损。这套单阶段检测器直接在原图上输出破损区域的边框，并用整张图中最高的框置信度决定是否提示复核。

**检测对象**　单类破损区域　·　**输入边长**　640 px　·　**随附权重**　seed 42

## 优化落在检测目标和告警阈值上

训练时只保留破损区域的标注框，无破损图保留为空标签。一张照片既可以输出多处破损的位置，也可以按最高框置信度给出一次图像告警。评估脚本在验证集上从 0.01 到 0.99 逐档试阈值，先取图像 F1 最高的一档，并列时再比准确率。得到的 0.14 用于测试，在 160 张破损图中提示了 153 张，在 144 张无破损图中误报了 9 张。[标签转换](scripts/prepare_insulator_damage.py#L56) · [阈值选择](scripts/evaluate.py#L185)

模型选型也做了对照。相同测试划分、seed 42、训练 100 轮，YOLOv8n 的框 mAP50–95 为 0.46932，YOLOv9s 为 0.51065，相差 **4.13 个百分点**。这是一次更换检测器的比较。上面的 0.14 控制出示告警的条件，框 mAP 则取自跨置信度的精度曲线。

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
