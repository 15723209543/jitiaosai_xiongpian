# 2026 胸部 X 光多标签分类竞赛工程

当前执行入口是 `submission/code/train.py` 与 `submission/code/predict.py`。2026-10-23 新增的《比赛参赛规则_胸片题.pdf》允许可核验的非医学预训练权重，并要求额外提交合规材料及 `cost.py`。**双模型尚未训练成功；当前 `submission/submission.csv` 是 2026-10-23 用已训练的旧单模型重新预测的评分版，不是双模型成绩。** 旧版本详情保存在 [历史 README](说明文档/相关文档/历史README_截至2026-10-22.md)，不会删除。

## 当前做法

- 十类多标签，按同一 `(Subject_id, Study_id)` 的多张胸片平均概率；每个 Study 固定输出类别 1—10 共十行，表头为 `Subject_id,Study_id,Predict_class,Probability`。
- ResNet18 从赛方训练数据产生的旧参数热启动；EfficientNet-B0 从公开 ImageNet-1K 自然图像权重初始化，仅使用赛方 `cxr_first/train` 监督微调。原始公开权重随材料附带，并在训练时校验 SHA-256。两网络各自训练，验证集选择个人最佳参数及融合权重。
- `valid` 保持独立，仅用于验证、早停及模型/融合参数选择；`test` 不进入训练或任何参数拟合。训练增强仅在训练阶段启用，推理为固定 FP32、`eval`、无梯度。
- 预处理统一缩放到 224×224，不裁剪；第二模型在网络入口转换到 ImageNet 均值方差。旧 ResNet18 的输入归一化不变。

## 目录

```text
项目根目录/
├─ 比赛参赛规则_胸片题.pdf
├─ cxr_first/                         # 官方数据；Git 忽略，不上传
├─ submission/
│  ├─ code/                           # 训练/预测/模型/工具与依赖
│  ├─ model/                          # 旧模型保留；训练后新增双模型参数与配置
│  ├─ pretrain_model/                 # 官方 ImageNet 公开权重与来源说明
│  ├─ licenses/                       # 许可证原文
│  ├─ cost.py                         # 规则第 7 条耗时核验
│  ├─ 模型核验材料与数据申明清单.xlsx
│  ├─ submission.csv                  # 当前旧单模型重新预测版；将来双模型训练后可重新生成
│  └─ results/submission.csv          # 旧单模型历史 CSV，不作为新模型结果
└─ 说明文档/                       # 设计、操作与训练记录
```

## 运行顺序

使用符合赛事要求的 Python 3.12、PyTorch 2.10.0、torchvision 0.25.0 环境，最好有 CUDA GPU。从项目根目录运行：

```powershell
python submission/code/predict.py
python submission/code/train.py           # 以后训练双模型时才运行
python submission/code/predict.py         # 训练后重新生成双模型 CSV
python submission/cost.py pictures_100 pictures_5
```

`train.py` 首先验证训练前的两个初始模型，然后按 `settings.py` 中的 `EPOCHS` 上限训练；每轮打印进度、训练损失/标签准确率、两个模型与融合的验证 Macro-AUROC，并比较是否保存。融合 AUROC 连续 5 轮未提升早停。训练只读取 `train` 与 `valid`，把最佳双模型保存到 `submission/model/best_dual_model.pth` 和 `dual_config.json`，不写答案 CSV。

`predict.py` 优先读取完整双模型参数；双模型尚未训练时自动读取现有单模型 `best_model.pth` 与 `config.json`，预测官方 `test` 并写入 `submission/submission.csv`。2026-10-23 已用单模型对 2218 张图重新运行，得到 1414 个 Study、14140 条数据行；旧 CSV 仍在 `submission/results/`，不会覆盖。没有测试集标签，不能报告测试准确率。

`cost.py` 使用与 `predict.py` 相同的模型加载和推理函数，只对主办方给的 100 张抽样图片做单图 batch=1 串行三轮计时，另以 5 张预热。若本地存在完整官方测试清单和图片，它会在计时之外按正式多视图 Study 逻辑核对新 `submission.csv`；缺少完整测试集时明确报告“无法核对”，绝不虚报 0 差异。两种结果必须分开理解：多视图 Study 的平均概率不能由抽中的一张图单独重现，此处需向主办方确认第 7 条的逐一比对口径。平均单张上限为 **100 秒**，最终以指定硬件复测为准。

## 两种提交物

1. 用于评分的 `submission.csv`：由 `predict.py` 生成，四列、每 Study 十行。
2. 合规核查材料 ZIP：建议命名“队伍名_最终提交材料.zip”。压缩包根目录应有 `code/`、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`模型核验材料与数据申明清单.xlsx`、`submission.csv` 及模型文件清单。**当前只完成单模型评分 CSV，尚未制作最终核验 ZIP。** 如以单模型版制作材料，核验表须如实改为单模型、只声明实际使用的权重；不能把现有“计划使用双模型”表格直接当成单模型最终声明，也不能混装双模型权重。

本次已准备真实的 [预训练权重来源与哈希](submission/pretrain_model/来源与核验.md) 和许可证。不能使用医学预训练、外部医学数据、测试集拟合或测试时训练。模型权重及必要配置解压后须符合 500MB 限额；最终文件清单和耗时日志需随材料核验。

详细操作与规则对照见 [提交目录说明](submission/README.md)、[新规程适配方案](说明文档/相关文档/2026新规程适配方案.md) 和 [训练记录](说明文档/训练记录/README.md)。本项目仅用于竞赛研究，不用于临床诊断。
