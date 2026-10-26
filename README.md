# 2026 胸部 X 光多标签分类竞赛工程

执行入口为 `submission/code/train.py`（ResNet18 + EfficientNet-B0 续训）、`submission/code/train_single.py`（ConvNeXt-Tiny 续训）和 `submission/code/predict.py`（默认双模型预测）。《比赛参赛规则_胸片题.pdf》允许可核验的非医学预训练权重，并要求合规材料及 `cost.py`。**当前 `submission/submission.csv` 是已核对官网 73.51 分的双模型版本；不要在下一次训练前运行预测覆盖它。** 历史版本见 [历史 README](说明文档/相关文档/历史README_截至2026-10-22.md)。

## 当前做法

- 十类多标签，按同一 `(Subject_id, Study_id)` 的多张胸片平均概率；每个 Study 固定输出类别 1—10 共十行，表头为 `Subject_id,Study_id,Predict_class,Probability`。
- 双模型首次训练由旧 ResNet18 和公开 ImageNet-1K EfficientNet-B0 初始化；已有双模型时直接从 `best_dual_model.pth` 续训。ConvNeXt-Tiny 同样从已有最佳模型续训，并降低续训学习率。所有训练仅使用赛方 `cxr_first/train`；原始公开权重、来源和许可证已保留。
- `valid` 保持独立，仅用于验证、早停及模型/融合参数选择；`test` 不进入训练或任何参数拟合。ConvNeXt 续训可在部分训练批次使用 MixUp 缓解过拟合（`CXR_MIXUP_PROB=0` 可关闭做对照）；推理为固定 FP32、`eval`、无梯度。
- 预处理统一缩放到 224×224，不裁剪；第二模型在网络入口转换到 ImageNet 均值方差。旧 ResNet18 的输入归一化不变。

## 目录

```text
项目根目录/
├─ 比赛参赛规则_胸片题.pdf
├─ cxr_first/                         # 官方数据；Git 忽略，不上传
├─ submission/
│  ├─ code/                           # 训练/预测/模型/工具与依赖
│  ├─ model/                          # 旧单模型、现有双模型、ConvNeXt 实验权重
│  ├─ pretrain_model/                 # 官方 ImageNet 公开权重与来源说明
│  ├─ licenses/                       # 许可证原文
│  ├─ cost.py                         # 规则第 7 条耗时核验
│  ├─ 模型核验材料与数据申明清单.xlsx
│  ├─ submission.csv                  # 官网已核实 73.51 分的双模型 CSV
│  └─ README.md                       # 核验包筛选与操作说明
└─ 说明文档/                       # 设计、操作、训练记录和实验归档
   └─ 实验归档/                   # 旧评分结果、未评分的三模型输出
```

## 运行顺序

使用符合赛事要求的 Python 3.12、PyTorch 2.10.0、torchvision 0.25.0 环境，最好有 CUDA GPU。从项目根目录运行：

代码按 `submission/code/settings.py` 的实际位置确定项目根目录，不依赖 PyCharm 的工作目录。数据集须与 `submission/` 同级，目录名为 `cxr_first/`（或 `dataset/`），其中须有 `train.csv`、`valid.csv`、`test.csv` 及相应图片目录；不会向上查找其他项目的数据。若目录另有名称，可设置 `CXR_DATA_ROOT` 为绝对路径，或设置相对于项目根目录的路径。项目搬家后无需修改源码中的盘符。训练入口是 `train.py`，不是 `settings.py`；若老师电脑仍显示 `parents[:2]`，说明当地代码尚未更新到当前提交。

```powershell
python submission/code/train.py           # 继续训练双模型；不改写提交 CSV
$env:CXR_SINGLE_MODEL = 'convnext_tiny'
python submission/code/train_single.py    # 继续训练 ConvNeXt；不改写提交 CSV
python submission/code/predict.py         # 仅需生成新双模型 CSV 时执行；会覆盖现有 73.51 分文件
python submission/code/predict_joint.py --check --device cpu  # 仅检查三模型，不生成 CSV
python submission/cost.py pictures_100 pictures_5
```

两个训练入口都先验证 epoch 0 基线，再逐轮打印进度、训练损失和验证 Macro-AUROC；只在各自验证成绩严格提高时保存最佳参数，不写答案 CSV。现有双模型与 ConvNeXt 都会从各自最佳参数继续训练，避免重复从头开始。训练日志见 `说明文档/训练记录/`。

`predict.py` 优先读取完整双模型参数，写入 `submission/submission.csv`。三模型方案仅作为实验，运行 `predict_joint.py` 会写到 `说明文档/实验归档/submission_joint.csv`，不会替换已评分最高的 CSV。评分文件对 2218 张图生成 1414 个 Study、14140 条数据行；每个 Study 都有 1—10 类完整概率。没有测试集标签，不能报告测试准确率。

`cost.py` 使用与 `predict.py` 相同的模型加载和推理函数，只对主办方给的 100 张抽样图片做单图 batch=1 串行三轮计时，另以 5 张预热。若本地存在完整官方测试清单和图片，它会在计时之外按正式多视图 Study 逻辑核对新 `submission.csv`；缺少完整测试集时明确报告“无法核对”，绝不虚报 0 差异。两种结果必须分开理解：多视图 Study 的平均概率不能由抽中的一张图单独重现，此处需向主办方确认第 7 条的逐一比对口径。平均单张上限为 **100 秒**，最终以指定硬件复测为准。

## 两种提交物

1. 用于评分的 `submission.csv`：由 `predict.py` 生成，四列、每 Study 十行。
2. 合规核查材料 ZIP：建议命名“队伍名_最终提交材料.zip”。压缩包根目录应有 `code/`、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`模型核验材料与数据申明清单.xlsx` 和历史最高分 `submission.csv`。最终材料仅放对应最高分 CSV 的双模型与必要 EfficientNet 预训练权重；ConvNeXt 是后续实验，不应混装入当前最终核查 ZIP。上传前须如实填写核验表与实际耗时。

本次已准备真实的 [预训练权重来源与哈希](submission/pretrain_model/来源与核验.md) 和许可证。不能使用医学预训练、外部医学数据、测试集拟合或测试时训练。模型权重及必要配置解压后须符合 500MB 限额；最终文件清单和耗时日志需随材料核验。

两次外部训练的成绩、哈希与优化依据见 [导入核对](说明文档/相关文档/2026-10-26-外部模型导入核对与计划.md) 与 [训练记录](说明文档/训练记录/README.md)。最终材料目录见 [提交目录说明](submission/README.md)。本项目仅用于竞赛研究，不用于临床诊断。
