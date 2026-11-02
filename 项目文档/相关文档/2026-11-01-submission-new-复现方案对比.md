# submission_new：78.01 参考方案与本项目对比

来源：用户提供的《胸片项目完整实验与提交报告_第1至21轮.md》（2026-11-01）。附件是实验报告，不含原始训练 runtime、三份权重、原始分组清单或比赛平台回执。本目录实现的是报告已写明的训练配方与推理规则，**不能在未完成训练和官网评分前宣称复得 78.01**。

| 项目 | 本仓库已训练的最高官网成绩版 `submission2` | 参考报告最高分版 | `submission_new` 实现 |
|---|---|---|---|
| 官网成绩 | 75.75 | 78.01（附件记录，非本仓库实测） | 尚无成绩 |
| 骨干 | EfficientNet-B3、ConvNeXt-Tiny、DenseNet121 | 三份独立 EfficientNetV2-S | 三份独立 EfficientNetV2-S |
| 数据单位 | 按图训练，Study 聚合用于验证/推理 | 按 Study 训练；最多两视图，所有视图用于推理 | 同右；多标签分号完整解析 |
| 训练数据 | 官方 train，独立 valid 选模 | 开发期分组验证；固定配方后 train+valid 全量重训 | 开发模式 train/valid；最终模式 train+valid，固定 7 轮，不再选模 |
| 初始化 | 三种 ImageNet 权重 | 三成员分别从 ImageNet EfficientNetV2-S 初始化 | 官方权重 SHA-256 校验，三个分类头分别随机初始化 |
| 损失/正则 | ASL | sqrt 正权上限 4 的 BCE、SAM、Mixup、EMA | 同右；D1/D2 rho=0.05，E1 rho=0.10 |
| 推理 | 多模型概率融合 | Study 内 logit 平均→sigmoid；模型间概率等权平均 | 同右；FP32 推理，每 Study 十类完整概率 |

参考报告的三份全量模型：D1（seed 20261021, rho 0.05）、D2（seed 20261022, rho 0.05）、E1（seed 20261021, rho 0.10），Mixup alpha 均为 0.2，384 px、Study batch 24、AdamW 骨干 1e-4/头 5e-4、weight decay 1e-4、dropout 0.2、EMA 0.999、warmup 2、cosine 30 的前 7 轮、梯度裁剪 5。每份从同一公开非医学 ImageNet 权重**独立开始**，不是旧 checkpoint 续训；三个模型分别训练，最后合成一份完整权重。参考报告声称的 78.01 也依赖其数据划分、图像预处理、随机流、阈值来源和平台环境；这些原始实现未随附件提供，不能保证逐值一致。

赛事规则核对：`比赛参赛规则_胸片题.pdf` 第 1、3、6、8 条及 2026-10-27 补充说明允许公开非医学 ImageNet 权重、允许在冻结选型后合并官方 valid 训练、允许固定多模型融合；合并后的 valid 不能再用于 checkpoint 或阈值选择。推理权重与必要配置解压后须小于 500 MB；耗时测评为指定硬件 100 张图、batch=1、端到端三轮均值，均须训练完成后实测。不得用测试集拟合参数。

训练流程：

1. `CXR_NEW_STAGE=develop` 仅用官方 train 训练并对独立 valid 逐轮打印 AUC；这是可选的配方检查，不会冒充参考报告原始 selection/audit 划分。
2. `CXR_NEW_STAGE=final` 使用官方 train+valid，按已冻结的 D1、D2、E1 配方固定训练 7 轮；全量训练没有独立 valid 指标，不打印伪造的验证 AUC。仅由 `train.py` 生成 `model/best_model.pth`。
3. `predict.py` 加载三成员固定权重，按 Study 全部图片生成 `submission.csv`，每 Study 恰好十行；不能在训练脚本内写答案。
4. `cost.py` 复用 `predict.py` 的加载/前向函数；完成训练后实测时延。训练后更新模型核验清单与实际权重 SHA-256，再形成正式提交包。

依赖：[Torchvision EfficientNetV2-S 官方文档](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.efficientnet_v2_s.html)、[SAM 原论文（ICLR 2021）](https://openreview.net/pdf?id=6Tm1mposlrM)。本实现不使用医学预训练、外部医学数据或测试集调参。
