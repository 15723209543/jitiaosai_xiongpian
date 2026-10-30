# 2026 胸部 X 光多标签分类竞赛工程

原方案 `submission/` 的正式代码仅有 `code/train.py`、`predict.py`、`model.py`、`utils.py` 四份 Python 文件，另附 `requirements.txt`。当前模型配置为 DenseNet121 + EfficientNet-B0 双模型；提交 `0926f14` 记载官网 **74.02 分**，但成绩与 CSV 哈希仍应以官网记录复核。默认训练使用非对称损失（ASL），可用 `CXR_LOSS=cb_asymmetric` 试验基于 CVPR 2019 类别有效样本数的正类加权。原方案只有独立验证集 Macro-AUROC 严格提高才替换模型参数；训练不会改写 CSV。

## 当前做法

- 十类多标签，按同一 `(Subject_id, Study_id)` 的多张胸片平均概率；每个 Study 固定输出类别 1—10 共十行，表头为 `Subject_id,Study_id,Predict_class,Probability`。
- 默认将官方 ImageNet-1K 权重载入 DenseNet121 特征层，EfficientNet-B0 保留当前最佳参数；已有双模型只作验证基线，只有新组合验证 Macro-AUROC 更高才覆盖。`CXR_FIRST_INIT=resume` 仅在已保存同架构双模型后可用。训练损失默认 ASL，可用 `CXR_LOSS=weighted_bce` 做原方案对照。
- 原方案的 `valid` 仅用于验证、早停和融合权重选择；`test` 不进入训练或任何参数拟合。推理为固定 FP32、`eval`、无梯度。
- 预处理统一缩放到 224×224，不裁剪；新 DenseNet121 与 EfficientNet-B0 在网络入口转换到 ImageNet 均值方差。旧 ResNet18 权重仍按原归一化推理。

## 目录

```text
项目根目录/
├─ 比赛参赛规则_胸片题.pdf
├─ 【赛项规程】2026年第八届全国高校计算机能力挑战赛.pdf
├─ cxr_first/                         # 官方数据；Git 忽略，不上传
├─ submission/
│  ├─ code/                           # 四份 Python 文件及 requirements.txt
│  ├─ model/                          # 当前双模型权重与配置
│  ├─ pretrain_model/                 # DenseNet121、EfficientNet-B0 原始公开权重
│  ├─ licenses/                       # 对应许可证原文
│  ├─ cost.py                         # 规则第 7 条耗时核验
│  ├─ 模型核验材料与数据申明清单.xlsx  # 当前文件哈希与数据声明
│  └─ submission.csv                  # 最新提交记录为 74.02 分，官网与哈希仍需复核
├─ submission3/                       # 同结构实验副本；train＋valid 训练，同集 AUC 仅监测
├─ submission4/                       # 从最高分 submission 复制；可选独立抽样或互斥留出
└─ 说明文档/                       # 非提交文档、历史记录和实验归档
```

## 运行顺序

使用符合赛事要求的 Python 3.12、PyTorch 2.10.0、torchvision 0.25.0 环境，最好有 CUDA GPU。从项目根目录运行。与其他任务共用显卡时，先检查空闲显存，可用 `CXR_BATCH_SIZE` 降低批量，并用 `CXR_GPU_MEMORY_FRACTION` 限制本进程的分配比例；显存不足时不要启动训练：

路径配置在 `submission/code/utils.py`。数据集须与 `submission/` 同级，目录名为 `cxr_first/`（或 `dataset/`），其中有 `train.csv`、`valid.csv`、`test.csv` 和对应图片目录。若目录另有名称，可设置 `CXR_DATA_ROOT` 为绝对路径或相对于项目根目录的路径。代码不依赖 PyCharm 工作目录，也不向上搜索其他项目数据。

```powershell
python submission/code/train.py           # 默认试训 DenseNet121 + ASL；不改写提交 CSV
python submission/code/predict.py         # 仅选定新模型后执行；会覆盖当前 CSV
python submission/cost.py pictures_100 pictures_5
```

`train.py` 先验证 epoch 0 候选基线，再逐轮打印进度、累计图片级 ACC/损失，以及整轮 Study 级验证 ACC、Macro-AUROC；仅当候选验证 AUROC 同时严格高于本次基线和当前配置中已保存的 AUROC 时覆盖最佳参数，ACC 不作为更新依据，不写答案 CSV。当前默认最多 10 轮，可用 `CXR_EPOCHS` 调整；连续 10 轮均无进步时提前停止。训练日志见 `说明文档/训练记录/`。论文方法不保证官网分数提升。

每次重新启动训练都从第 1 轮计数；默认试验保留旧 EfficientNet 最佳权重和旧组合 AUROC，DenseNet121 从公开自然图像权重开始，不继承旧轮次、优化器或学习率调度状态。若新版曾超过旧版并保存，可设 `CXR_FIRST_INIT=resume` 从新版权重继续训练；若当前 PTH 仍是旧 ResNet18，该选项会明确报错。若本次无提升，原模型不变。

`predict.py` 根据模型配置自动识别旧版 ResNet18 或新版 DenseNet121，写入 `submission/submission.csv`。当前评分文件对应 2218 张图、1414 个 Study、14140 条数据行；每个 Study 都有 1—10 类完整概率。没有测试集标签，不能报告测试准确率。**在新模型真正训练并获得更高验证 AUC 前，不要运行它覆盖已评分 CSV。**

`cost.py` 使用与 `predict.py` 相同的模型加载和推理函数，只对主办方给的 100 张抽样图片做单图 batch=1 串行三轮计时，另以 5 张预热。若本地存在完整官方测试清单和图片，它会在计时之外按正式多视图 Study 逻辑核对新 `submission.csv`；缺少完整测试集时明确报告“无法核对”。多视图 Study 的平均概率不能由抽中的一张图单独重现，此处需向主办方确认第 7 条的逐一比对口径。较早赛项规程写 100 ms，后补《比赛参赛规则》写平均 100 秒；执行前应以主办方对本赛项的最新口径为准。

## 两种提交物

1. 用于评分的 `submission.csv`：由 `predict.py` 生成，四列、每 Study 十行。
2. 合规核查材料 ZIP：按规程附录 A，以 `submission/` 的内容作为压缩包根目录。当前目录已补齐核验表和两份原始公开权重；指定硬件耗时仍须实测并如实填写。

预训练来源与哈希见 [预训练权重来源与核验](相关文档/预训练权重来源与核验.md)。不能使用医学预训练、外部医学数据、测试集拟合或测试时训练。模型权重及必要配置解压后须符合 500MB 限额。每次模型或损失改动后，应核对权重、配置、评分 CSV 和核验材料属于同一版本。

历史实验与旧代码可从 Git 历史记录和 [实验归档](实验归档/) 查阅；不进入当前正式提交目录。本项目仅用于竞赛研究，不用于临床诊断。

## submission3 合并数据实验

`submission3/` 是 `submission/` 的完整独立副本，已复制相同模型权重、配置及预测 CSV；预测入口为 `python submission3/code/predict.py`。其训练入口把官方 `train`＋`valid` 合并训练，并在同一合并集上记录 AUC。按《比赛参赛规则》第 3 条，合并后的 `valid` 不能再用于早停、checkpoint 选择或调参；因此轮数和融合权重预先固定，仅保存预定的最后一轮，同集 AUC 只作观察。新目录默认 batch=4、显存上限 45%，且启动前要求至少 5000 MiB 空闲显存。该指标不能与原配置的独立 `valid` AUC 或官网分数直接比较。当前未进行新方案训练，现有模型可预测；详情见 [submission3 合并训练验证方案](相关文档/2026-10-29-submission3-合并训练验证方案.md)。

## submission4 抽样方案

`submission4/` 从当前最高分的 `submission/` 复制。`submission4/code/utils.py` 中的 `80` 可直接修改，也可设置 `CXR_SAMPLE_PERCENT`；`CXR_SAMPLE_MODE=independent` 分别抽取训练和评估 Study（允许重叠），`holdout` 则按设定比例训练、其余互斥留出。两种模式的评估 AUC 只供观察，固定轮次末尾保存；详见 [submission4 抽样训练方案](相关文档/2026-10-30-submission4-抽样训练方案.md)。
