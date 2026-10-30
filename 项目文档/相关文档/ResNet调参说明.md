# ResNet 调参版（旧版单模型历史记录）

> 旧路径和参数仅供追溯；2026-10-23 新参赛规则版用法见 [当前 README](README.md)。

当前 `train.py`/`predict.py` 已改为 ResNet18 + EfficientNet-B0 双模型；本文件保留旧版单模型调参记录。新用法以 [README.md](README.md) 和 [2026双模型设计.md](../项目文档/相关文档/2026双模型设计.md) 为准；旧权重与旧配置仍保留在原路径。

本目录的单模型 ResNet-18 代码从历史得分 72 的 `v1.4.1` 版本恢复；当前参数已重新训练，用户报告官网成绩为 69.76。修改 `submission/code/settings.py` 后，从项目根目录运行：

```bash
python submission/code/train.py
python submission/code/predict.py
```

每次训练均从随机初始化开始，不读取已有权重，也不续训。预测加载当前保存的最佳权重及配套配置。再次训练会更新 `submission/model/best_model.pth`；若要保留当前得分 69.76 的权重，请先从 Git 历史恢复或另行备份。

## 默认设置

| 设置 | 值 |
|---|---|
| 实验名 | resnet18_224_weighted_bce |
| 网络 | 标准 ResNet-18，从零训练 |
| 输入 | 224×224 RGB |
| 批量 | 16 |
| 优化器 | AdamW |
| 初始学习率 | 1e-4 |
| 权重衰减 | 1e-4 |
| Dropout | 0.2 |
| 损失 | 加权 BCE，权重为训练图片负正比的平方根 |
| 增强 | 训练集轻度旋转、平移、缩放；验证和测试不增强 |
| 调度 | 验证 AUC 停滞时减半学习率，最低 1e-6 |
| 最多轮数 | 5（当前设置；历史实验为 30） |
| 早停 | 连续 8 轮 AUC 不提高 |
| 梯度裁剪 | 最大范数 5 |
| AMP | 有 CUDA 时启用，CPU 使用普通精度 |

当前训练使用 5 轮并选第 4 轮参数，验证 Macro-AUROC 为 `0.75005059`。224 输入及更深网络在 CPU 上会增加训练时间；历史 72 分和当前 69.76 分对应不同权重。

## 调试入口

所有实验参数集中在 `code/settings.py`：

- `ARCHITECTURE`：`resnet18`、`resnet34`、`resnet50`。
- `STEM`：`standard` 保留标准 7×7、步长2卷积和最大池化；`small` 使用 3×3、步长1卷积和 2×2 池化，总降采样倍数从32变为16。
- `IMAGE_SIZE`：先比较160、224、256。
- `LOSS`：`bce` 或 `weighted_bce`。
- `AUGMENT`：启用或关闭训练增强。
- `DROPOUT`、`LEARNING_RATE`、`WEIGHT_DECAY`、`BATCH_SIZE` 可分别比较。
- `USE_AMP` 控制 CUDA 混合精度。
- `EXPERIMENT_NAME` 标记实验，并决定日志目录；模型与提交 CSV 固定在 `submission/model/` 和 `submission/results/`。

建议一次只改变损失、输入尺寸、Dropout 或网络深度中的一项，保持相同验证集和随机种子；每次训练前先备份当前最佳权重。小幅差异可再换种子复验。

## 输出

默认实验生成：

```text
submission/model/best_model.pth
submission/model/config.json
submission/results/submission.csv
项目文档/训练记录/resnet18_224_weighted_bce/训练记录_*.log
项目文档/训练记录/resnet18_224_weighted_bce/训练记录_*.csv
```

模型按 Study 级验证 Macro-AUC 选择。日志 CSV 记录每轮训练损失、验证损失、AUC/F1、各类别 AUC/F1，以及本轮和下一轮学习率。加权训练损失与普通 BCE 验证损失的数值不能直接比较。

不对验证集搜索最优 F1 阈值，也不对预测概率重新映射。测试输出保留每个 Study 的全部十类原始概率，默认阈值为0.5。

恢复时已移除原目录中较早的 160 像素实验；随后当前 224 像素模型已重新训练。此前的其他权重仍可从 Git 历史或项目归档中恢复。

## 检查

提交前已运行原有的 7 项回归测试，均通过。按本次目录精简要求，测试脚本不再放在当前 `submission/` 中；需要时可从 Git 历史版本取回。
