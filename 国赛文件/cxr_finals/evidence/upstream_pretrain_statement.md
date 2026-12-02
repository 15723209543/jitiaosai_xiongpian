# 上游预训练权重及主数据集说明（对应国赛规则第一条及清单 A4）

## 1. 所用预训练模型与版本
- **模型名称**：EfficientNetV2-S（`torchvision.models.efficientnet_v2_s`，权重标识 `EfficientNet_V2_S_Weights.IMAGENET1K_V1`）
- **来源框架与版本**：PyTorch / torchvision `v0.25.0`（官方公开仓库）
- **公网直链**：`https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth`
- **文件哈希（SHA-256）**：`dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`
- **本地核验文件**：`evidence/efficientnet_v2_s-dd5fe13b.pth`（86,721,253 Bytes，仅用于上游来源核验，不参与最终测试集推理）
- **开源许可证**：BSD-3-Clause（全文见 `licenses/torchvision_BSD-3-Clause.txt`），允许赛事使用与再分发，非 gated 模型，非 NC 限制协议。

## 2. 上游预训练主数据集说明
- **预训练主数据集**：**ImageNet-1K**（ILSVRC 2012 通用自然图像分类数据集，包含 1,000 类日常自然物体图像，约 128 万张训练图），**非医学影像、非医学文献、非医学数据库**。
- **官方 Model Card / 文档来源**：
  - Torchvision 官方文档：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_v2_s.html
  - 官方说明该权重 `IMAGENET1K_V1` 由 torchvision 基于 Tan & Le (ICML 2021) 训练配方在 **ImageNet-1K** 通用自然图像数据集上从头复现训练得到（Top-1 Acc 84.228%）。
- **原始论文**：
  - Mingxing Tan, Quoc V. Le. *EfficientNetV2: Smaller Models and Faster Training*. ICML 2021 (arXiv:2104.00298), Section 4.
