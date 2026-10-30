# submission4 抽样训练方案

`submission4/` 从当前最高分 `submission/` 完整复制模型、预测代码、CSV 与核验材料；训练入口以已提交的 `submission3` 固定轮次训练代码为基础。此次仅改代码并做 CPU 运行测试，不启动训练，也不覆盖已有权重或预测 CSV。

## 抽样参数

- `submission4/code/utils.py` 的 `SAMPLE_PERCENT` 默认 `80`，可直接改数字，也可在启动前设置 `CXR_SAMPLE_PERCENT`。抽样以 `(Subject_id, Study_id)` 为单位，同一 Study 的多张图片始终一起进入某一子集。
- `CXR_SAMPLE_MODE=independent` 为默认：从完整 `train+valid` 各随机抽取指定比例的 Study，分别作为训练集和评估集。两次抽样可能重叠；80%/80% 时预期约 64% 的全部 Study 同时出现于两边，评估 AUC 不能视为独立验证。
- `CXR_SAMPLE_MODE=holdout`：随机抽取指定比例训练，其余 Study 用于评估。80% 时即 80%/20%，两侧无共同 Study。
- 不设 `CXR_SAMPLE_SEED` 时每次启动生成新随机种子；设置该变量可复现抽样。种子、模式、比例与样本数写入日志和新模型配置。

## 赛事规则与保存方式

《比赛参赛规则_胸片题.pdf》第 3 条允许 `valid` 并入训练，但之后不得用于早停、checkpoint 选择或超参数调整。两种抽样模式都可能让原 `valid` 进入训练，因此两种评估 AUC 都**只记录，不用于选模**。轮数和融合权重在训练前固定，只保存最后一轮；`test` 不参与训练或调参。训练不会自动改写 `submission4/submission.csv`。

`submission4` 默认 batch=4、进程显存上限 45%，启动前需至少 5000 MiB 空闲显存。现有模型仍是来自 `submission` 的 DenseNet121＋EfficientNet-B0，当前配置内的 0.78373642 是原独立 `valid` AUC，不能与抽样评估 AUC 直接比较。

## 本次核验

- 小型合成数据测试：20 个 Study 的独立 80%/80% 抽样得到训练 16、评估 16、重叠 12；互斥 80%/20% 得到训练 16、评估 4、重叠 0。
- 官方数据读取测试：全集 19,372 个 Study、31,766 张图；用固定种子 `20261030` 的互斥 80%/20% 抽样得到训练 15,498 个 Study／25,385 张图，评估 3,874 个 Study／6,381 张图，无重叠。
- 本次未启动训练，现有模型与预测 CSV 保持复制时的内容。
