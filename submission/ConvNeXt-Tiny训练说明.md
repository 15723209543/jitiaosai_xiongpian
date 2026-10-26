# ConvNeXt-Tiny 单模型 GPU 训练

在项目根目录的终端运行；正式训练由用户自行启动。请先用满足赛事版本且能识别 NVIDIA GPU 的 Python 解释器。现有模型会从最佳比赛权重续训；没有权重时才校验并载入公开 ImageNet 原始权重。CUDA 不可用时入口直接退出，不会偷偷退回 CPU。

```powershell
$env:CXR_SINGLE_MODEL = 'convnext_tiny'
python submission/code/train_single.py --check
python submission/code/train_single.py
```

`--check` 只执行 GPU 运算自检，不读取比赛图片或启动训练。当前执行会话未暴露 GPU 设备，因此 GPU 实测需要在用户本机终端完成。

默认配置：

| 参数 | 设置 |
|---|---|
| 网络 | 一个 ConvNeXt-Tiny，十标签输出 |
| 初始化 | 有最佳比赛权重则直接续训；首次训练才校验官方 ImageNet-1K 原始权重 SHA-256 |
| 图片 | RGB，224×224；整体缩放，无中心裁剪 |
| 训练增强 | 轻微亮度/对比度扰动；约 25% 批次使用 MixUp（alpha=0.2），不裁剪；验证和预测无随机增强 |
| Batch size | 8 |
| 最大轮数 | 30；验证 AUROC 连续 5 轮不提升时仍会提前停止 |
| 优化器 | AdamW，weight_decay=1e-4 |
| 预训练骨干及末端 LayerNorm 学习率 | 首次 1e-5；现有最佳参数续训 3e-6 |
| 新十标签分类头学习率 | 首次 1e-4；现有最佳参数续训 3e-5 |
| 损失 | 加权 BCE，正类权重只用训练集计算 |
| GPU 训练精度 | AMP |
| 验证 | FP32，同一 Study 的多图平均概率，按 Macro-AUROC 保存最佳参数 |
| 早停 | 验证 Macro-AUROC 连续5轮未提升 |

数据默认读取项目根目录 `cxr_first/`（也支持 `dataset/` 和显式的 `CXR_DATA_ROOT`）。训练只用 `train` 和 `valid`；`test` 仅在 `--predict` 模式读取。

结果位于本项目目录：

- `submission/model/single_convnext_tiny/best_model.pth`：最佳模型，内部包含权重、配置和验证成绩。
- `submission/model/single_convnext_tiny/config.json`：便于阅读的配置副本。
- `说明文档/训练记录/single_convnext_tiny/`：本次日志与逐轮指标 CSV。

再次运行时会加载该目录已保存的最佳模型继续微调，重新创建优化器和调度器；这是从最佳权重微调，不是恢复中断时的完整优化器状态。当前旧模型和双模型结果使用各自目录。

新优化针对第 4 轮后验证 AUROC 回落：续训学习率降至初训的 30%，并只在训练批次加入少量 MixUp 缓解过拟合。可用 `$env:CXR_MIXUP_PROB = '0'` 做无 MixUp 对照；必须用独立 valid 的 Study Macro-AUROC 判定是否真正更好。此方案尚未训练，不保证达到 0.80。

若显存不足，可把批量调为4：

```powershell
$env:CXR_BATCH_SIZE = '4'
python submission/code/train_single.py
```

训练结束后生成提交 CSV：

```powershell
python submission/code/train_single.py --predict
```

输出为 `submission/single_convnext_tiny_submission.csv`，每 Study 十行概率。此命令使用相同预处理与 Study 聚合方式；不会覆盖已有 `submission/submission.csv`。

原始权重来源、哈希和许可证见 [来源与核验](pretrain_model/来源与核验.md)。此前保存的模型验证 Macro-AUROC 为 0.7834；后续是否达到 0.80 须以新训练记录为准。
