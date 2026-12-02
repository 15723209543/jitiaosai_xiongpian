# 上游预训练模型与训练数据说明

- **模型名称与版本**：`torchvision.models.mobilenet_v3_small`（`torchvision` 0.28.0，预训练权重标识 `MobileNet_V3_Small_Weights.IMAGENET1K_V1`）
- **权重公开下载链接**：`https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth`
- **权重文件 SHA-256**：`047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`
- **开源许可证**：BSD-3-Clause（随包附于 `licenses/torchvision_BSD3_LICENSE.txt`），允许赛事使用及再分发。
- **上游预训练主数据集**：ImageNet-1K（ILSVRC2012），由约 128 万张、1000 类通用自然图像组成（参考 torchvision 官方文档 `https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html` 及论文 Howard et al., *Searching for MobileNetV3*, ICCV 2019）。上游主数据集非医学影像、医学文献或医学数据库，符合《国赛比赛参赛规则》第一条要求。
- **训练数据说明**：本参赛模型在赛方官方提供的训练集（省赛训练集 `cxr_first/train` 与国赛新增训练集 `人工智能_决赛/train`）上进行有监督微调，未使用任何外部数据集。
