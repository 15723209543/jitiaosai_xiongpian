# ResNet 调参版

本目录是历史上官网提交得分 72 的单模型 ResNet-18 实验，从 `v1.4.1` 的 `submission2/` 恢复到当前 `submission/`。修改 `submission/code/settings.py` 后，从项目根目录运行：

```bash
python submission/code/train.py
python submission/code/predict.py
```

每次训练均从随机初始化开始，不读取已有权重，也不续训。预测加载当前保存的最佳权重及配套配置。再次训练会更新 `submission/model/best_model.pth`；若要保留得分 72 的历史权重，请先从 Git 历史恢复或另行备份。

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
| 最多轮数 | 30 |
| 早停 | 连续 8 轮 AUC 不提高 |
| 梯度裁剪 | 最大范数 5 |
| AMP | 有 CUDA 时启用，CPU 使用普通精度 |

这是当时得分 72 的配置；224 输入及更深网络在 CPU 上会增加训练时间。官网成绩对应这份历史提交，不保证重新训练后得分不变。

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
说明文档/训练记录/resnet18_224_weighted_bce/训练记录_*.log
说明文档/训练记录/resnet18_224_weighted_bce/训练记录_*.csv
```

模型按 Study 级验证 Macro-AUC 选择。日志 CSV 记录每轮训练损失、验证损失、AUC/F1、各类别 AUC/F1，以及本轮和下一轮学习率。加权训练损失与普通 BCE 验证损失的数值不能直接比较。

不对验证集搜索最优 F1 阈值，也不对预测概率重新映射。测试输出保留每个 Study 的全部十类原始概率，默认阈值为0.5。

恢复时已移除原目录中较早的 160 像素实验，只保留当时得分 72 的 224 像素参数和结果。此前的其他版本仍可从 Git 历史或项目归档中恢复。

## 检查

在安装依赖的环境中运行：

```bash
python -m unittest discover -s submission/tests -v
```

回归检查覆盖模型深度和输入端切换、真实 ResNet 小样本反向训练、重新初始化、类别权重和普通 BCE、调度与早停、训练/验证增强隔离、每类指标、预测 CSV 及成对保存失败时的恢复。
