# submission2：三模型融合复现方案

用户提供的截图给出 **EfficientNet-B3、ConvNeXt384、DenseNet384 三模型结合**，没有具体变体、训练超参或融合权重。本项目具体复现为 EfficientNet-B3（300 输入）、ConvNeXt-Tiny（384 输入）、DenseNet121（384 输入），三个分支分别训练；融合权重只在独立 `valid` 上从预定的 0.1 步长正权重网格选择，三个权重和为 1。

## 基线与选择标准

- `submission2/` 复制当前最高官网分数 74.02 的 `submission/`，训练阶段先保留其模型和 `submission.csv` 作为回退；三模型通过验证并取得官网 75.51 分后，正式包已移除旧模型副本。
- 原模型配置记录的独立 `valid` Study 级 macro AUC 为 `0.7837364150221484`。三个分支分别保存独立 `valid` 上的最佳候选；只有三模型融合在同一份独立 `valid`、同一 Study 聚合和 AUC 函数下严格大于基线，才启用三模型预测并重新生成 `test` CSV。
- `train` 全量训练，`valid` 仅用于比较模型；不把 `valid` 合并进训练。`test` 标签未知，不参与训练、调参或模型选择。

## 训练配置

- 三个 Torchvision 骨干均用官方 ImageNet-1K V1 权重初始化特征层，重置为十个多标签输出。B3 输入 300×300、默认 batch 4；ConvNeXt-Tiny 和 DenseNet121 输入 384×384、默认 batch 2。各分支默认 3 轮。
- B3 官方权重：<https://download.pytorch.org/models/efficientnet_b3_rwightman-b3899882.pth>，SHA-256 `b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f`。
- ConvNeXt-Tiny 官方权重：<https://download.pytorch.org/models/convnext_tiny-983f1562.pth>，SHA-256 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`。
- DenseNet121 官方权重：<https://download.pytorch.org/models/densenet121-a639ec97.pth>，SHA-256 `a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395`。
- ImageNet 均值与标准差归一化；训练只做轻度亮度与对比度增强。Asymmetric Loss、AdamW，特征层学习率 `1e-5`，分类头 `3e-4`。通过 `CXR_COMPONENT` 选择三个分支，`CXR_COMPONENT_BATCH_SIZE` 和 `CXR_COMPONENT_EPOCHS` 调整批量和轮数；全部完成后用 `CXR_COMPONENT=finalize` 评估融合并按 AUC 门槛生成 CSV。
- 启动前至少需要 5000 MiB 空闲 CUDA 显存；本进程默认最多分配显存的 55%，可通过 `CXR_GPU_MEMORY_FRACTION` 调整。已有其他训练占用较高时不启动。

## 预测与核验

训练出三个分支候选且融合严格超过基线后，`predict.py` 读取 `model/three_model_config.json` 和三份 `candidate_*.pth`；历史代码保留原双模型读取分支；当前正式包只包含三模型。`submission2/submission.csv` 在三模型通过验证前保持为原最高分版本的 CSV。每轮验证 AUC 记录于 `项目文档/训练记录/submission2/` 的各模型目录。

Torchvision 模型说明：<https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b3.html>。

## 2026-10-30 实际结果

三个分支均使用原始 `train` 训练，在完全独立的 `valid` 上按 Study 级 macro AUC 保存各自最佳候选：EfficientNet-B3 三轮后 `0.77054455`，ConvNeXt-Tiny-384 两轮后 `0.79445027`，DenseNet121-384 两轮后 `0.75857945`。重新载入各候选并在同一 `valid` 上复算后，从预定的 0.1 步长正权重网格选出 B3 `0.2`、ConvNeXt `0.7`、DenseNet `0.1`，三模型融合 AUC 为 **`0.79523418`**，严格高于原独立验证 AUC `0.78373642`。因此启用三模型预测并重新生成 `submission2/submission.csv`。

新 CSV 涵盖 2,218 张测试图片、1,414 个 Study、14,140 行，四列格式及每 Study 十类概率均已核验。CSV SHA-256 为 `5ce23c373e465b1875b58c8cc94779e4b91dcb179e18d6750d82aa64f81de00f`。三份候选权重 SHA-256：B3 `b753155079c738e37dd8229750982984e34cad37e6e6814781643f3ab2ce7011`，ConvNeXt `45821e409b7e5c1f82eaaafec3c5bbe66a28debcd1a87e0eca1cbf0d2badd7e3`，DenseNet `fd985e7ad3f0a3fad6d1e7ba770bc29cbfbb9e2cb29a6a5a6bb5c91a9bdb5604`。模型申明表已更新为三模型版本，包内模型和原始权重合计 379,411,115 字节，低于 500 MB。本地 AUC 与官网分数口径不同。

原定 20:00 前交付未达成；三模型 CSV 于约 20:54 完成。本次训练与预测没有读取测试标签，也没有用 `test` 调整权重。

## 官网提交反馈

用户于 2026-10-30 反馈：`submission2` 三模型 CSV 已完成官网提交，成绩 **75.51**，版本标为 **V1.15.1**。这比原 `submission` 的 74.02 高 1.49 分。目前未收到官网截图或提交 ID，故此处按用户报告记录；对应本地 CSV 的 SHA-256 仍为 `5ce23c373e465b1875b58c8cc94779e4b91dcb179e18d6750d82aa64f81de00f`。

## 提交目录整理

旧双模型副本及 EfficientNet-B0 预训练权重已从 `submission2/` 移除，三份训练候选 JSON 归入 `项目文档/训练记录/submission2/候选配置/`。正式提交目录仅保留三模型推理及复现所需文件；模型核验表已按实际文件重算。

## 2026-10-31 ConvNeXt 续训

从既有最佳 ConvNeXt-Tiny-384 权重再训练 2 轮，训练仍仅使用官方 train，独立 valid 仅用于选模。该分支最佳 Study macro AUC 从 0.79445027 升为 0.79605553。与原 B3、DenseNet121 分支按预定网格重新选择融合权重后，三模型独立 valid AUC 从 0.79523418 升为 **0.79728330**；权重为 B3 0.2、ConvNeXt 0.6、DenseNet 0.2。由此生成的新 `submission2/submission.csv` SHA-256 为 `1c469621bd1f0835f8b231264480da343b21b8fbdda83b496ba30926c944cd4c`，共 14,140 行、1,414 个 Study；尚无官网成绩。原获用户报告 75.51 分的 CSV 保存在 `项目文档/实验归档/历史评分结果/submission2_20261030_75_51.csv`，不可把旧官网成绩直接归给新 CSV。

## 2026-10-31 继续训练与最终选择

ConvNeXt 从最佳候选再训练一轮，独立 valid AUC 为 0.79382634，低于其最佳 0.79605553，故没有替换。EfficientNet-B3 从最佳候选追加一轮后，独立 valid 分支 AUC 提升到 0.77437939；重新载入三分支并按同一预定网格选择权重 B3 0.2、ConvNeXt 0.7、DenseNet 0.1，三模型 Study macro AUC 从 0.79728330 升为 **0.79769484**。已据此生成新的 `submission2/submission.csv`，共 14,140 行、1,414 个 Study，SHA-256 为 `dbfddfd2f351cb8e5c4842f20b78bf6bd2f3b216d250557aaf2d5380adb0514f`。新 CSV 的官网成绩尚未知，旧 CSV 可从 Git 历史取回。

## 2026-10-31 官网评分

用户提供的官网截图显示：本版 CSV 于 2026-10-31 20:06:05 提交（ID 27518），得分 **75.75**。对应本地 CSV SHA-256 为 dbfddfd2f351cb8e5c4842f20b78bf6bd2f3b216d250557aaf2d5380adb0514f。截图中的文件名仅为 submission.csv，方案对应关系按用户说明记录；详见官网评分记录。
