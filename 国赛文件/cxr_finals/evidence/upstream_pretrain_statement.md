# 上游预训练权重及主数据集说明（对应国赛规则第一条及清单 A4）

## 1. 所用预训练模型与版本（主干一：EfficientNetV2-S）
- **模型名称**：EfficientNetV2-S（`torchvision.models.efficientnet_v2_s`，权重标识 `EfficientNet_V2_S_Weights.IMAGENET1K_V1`）
- **来源框架与版本**：PyTorch / torchvision `v0.25.0`（官方公开仓库）
- **公网直链**：`https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth`
- **文件哈希（SHA-256）**：`dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`
- **本地核验文件**：`evidence/efficientnet_v2_s-dd5fe13b.pth`（86,721,253 Bytes，仅用于上游来源核验，不参与最终测试集推理）
- **开源许可证**：BSD-3-Clause（全文见 `licenses/torchvision_BSD-3-Clause.txt`），允许赛事使用与再分发，非 gated 模型，非 NC 限制协议。
- **上游预训练主数据集**：**ImageNet-1K**（ILSVRC 2012 通用自然图像分类数据集，1,000 类日常物体，约 128 万张训练图），**非医学影像、非医学文献、非医学数据库**。
- **官方 Model Card / 论文来源**：
  - Torchvision 官方文档：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_v2_s.html
  - Mingxing Tan, Quoc V. Le. *EfficientNetV2: Smaller Models and Faster Training*. ICML 2021 (arXiv:2104.00298), Section 4.

## 2. 所用预训练模型与版本（主干二：ConvNeXt-Tiny）
- **模型名称**：ConvNeXt-Tiny（`torchvision.models.convnext_tiny`，权重标识 `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`）
- **来源框架与版本**：PyTorch / torchvision `v0.25.0`（官方公开仓库）
- **公网直链**：`https://download.pytorch.org/models/convnext_tiny-983f1562.pth`
- **文件哈希（SHA-256）**：`983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`
- **本地核验文件**：`evidence/convnext_tiny-983f1562.pth`（114,419,221 Bytes，仅用于上游来源核验，不参与最终测试集推理）
- **开源许可证**：BSD-3-Clause（全文见 `licenses/torchvision_BSD-3-Clause.txt`），允许赛事使用与再分发，非 gated 模型，非 NC 限制协议。
- **上游预训练主数据集**：**ImageNet-1K**（ILSVRC 2012 通用自然图像分类数据集，1,000 类日常物体自然图像，**非医学影像、非医学文献、非医学数据库**）。
- **官方 Model Card / 论文来源**：
  - Torchvision 官方文档：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_tiny.html
  - Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie. *A ConvNet for the 2020s*. CVPR 2022 (arXiv:2201.03545), Section 2 & Table 1.

## 3. 所用预训练模型与版本（主干三：ConvNeXt-Small）
- **模型名称**：ConvNeXt-Small（`torchvision.models.convnext_small`，权重标识 `ConvNeXt_Small_Weights.IMAGENET1K_V1`）
- **来源框架与版本**：PyTorch / torchvision `v0.25.0`（官方公开仓库）
- **公网直链**：`https://download.pytorch.org/models/convnext_small-0c510722.pth`
- **文件哈希（SHA-256）**：`0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a`
- **本地核验文件**：`evidence/convnext_small-0c510722.pth`（201,014,929 Bytes，仅用于上游来源核验，不参与最终测试集推理）
- **开源许可证**：BSD-3-Clause（全文见 `licenses/torchvision_BSD-3-Clause.txt`），允许赛事使用与再分发，非 gated 模型，非 NC 限制协议。
- **上游预训练主数据集**：**ImageNet-1K**（ILSVRC 2012 通用自然图像分类数据集，1,000 类日常物体自然图像，**非医学影像、非医学文献、非医学数据库**）。
- **官方 Model Card / 论文来源**：
  - Torchvision 官方文档：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.convnext_small.html
  - Zhuang Liu et al. *A ConvNet for the 2020s*. CVPR 2022 (arXiv:2201.03545), Section 2 & Table 1.

## 4. 所用预训练模型与版本（主干四：EfficientNetV2-M）
- **模型名称**：EfficientNetV2-M（`torchvision.models.efficientnet_v2_m`，权重标识 `EfficientNet_V2_M_Weights.IMAGENET1K_V1`）
- **来源框架与版本**：PyTorch / torchvision `v0.25.0`（官方公开仓库）
- **公网直链**：`https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth`
- **文件哈希（SHA-256）**：`dc08266a3779e28992d6a42528a32453f6361d0e4e247b5f20f45e13e7add499`
- **本地核验文件**：`evidence/efficientnet_v2_m-dc08266a.pth`（218,114,489 Bytes，仅用于上游来源核验，不参与最终测试集推理）
- **开源许可证**：BSD-3-Clause（全文见 `licenses/torchvision_BSD-3-Clause.txt`），允许赛事使用与再分发，非 gated 模型，非 NC 限制协议。
- **上游预训练主数据集**：**ImageNet-1K**（ILSVRC 2012 通用自然图像分类数据集，1,000 类日常物体自然图像，**非医学影像、非医学文献、非医学数据库**）。
- **官方 Model Card / 论文来源**：
  - Torchvision 官方文档：https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_v2_m.html
  - Mingxing Tan, Quoc V. Le. *EfficientNetV2: Smaller Models and Faster Training*. ICML 2021 (arXiv:2104.00298), Section 4.
