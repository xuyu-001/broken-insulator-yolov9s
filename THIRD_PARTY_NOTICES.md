# 第三方软件与数据说明

## Ultralytics

本项目使用 Ultralytics 8.4.210 完成 YOLOv9s 的训练、推理和模型导出。Ultralytics 软件的复制、修改、分发和商业使用受其当前许可证约束。发布代码、容器或二进制产品前，应直接检查 Ultralytics 官方仓库中随版本附带的许可证文本，并按其要求提供通知和对应源代码。

参考：

```text
https://github.com/ultralytics/ultralytics
```

## 数据集

数据集通过 ModelScope 的 `yxizhong/insulator_data` 单独下载。页面标注 Apache License 2.0，但平台元数据不能替代对底层图片、标注和采集来源的独立核验。

数据集不包含在本发布包中。下载、训练、再发布数据或发布派生数据集之前，应确认原始权利人的许可、署名和再分发要求。

## 项目代码许可证

项目代码沿用本仓库现有的 `LICENSE`（GNU AGPL v3），来源与署名说明保留在 `NOTICE.md`。
