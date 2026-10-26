# 训练记录

每次运行 `submission/code/train.py`，程序会在本目录自动创建一份：

```text
训练记录_YYYYMMDD_HHMMSS_ffffff.log
```

日志与终端同步，包含设备、数据量、训练参数、阶段进度、每轮 loss/accuracy/Macro-AUC/Macro-F1、最佳轮次和模型路径。训练完成后可在文件末尾手工补充官网提交日期、官网得分和对应 Git 版本号。

从 `v1.0.2` 起，`进度: 已处理图片/总图片` 表示图片数量，后面的 `batch: 当前批次/总批次` 才表示批次。此前日志中的 `404/3793` 是 404 个批次（批量为 8 时共 3232 张图片），不是 404 张图片。

训练记录属于项目文档，应随代码版本保留；`cxr_first` 数据集仍禁止提交。

当前 `v1.2.2` 正式记录为 `训练记录_20261017_131643_937869.log`：共执行 23 轮，
第 18 轮保存最佳 `cnn_v2`，验证 Macro-AUC 为 `0.7600544`，原始 0.5 阈值
Macro-F1 为 `0.3227999`；训练结束后只用官方验证集完成逐类概率校准，校准后
Macro-F1 为 `0.4257506`，模型权重本身未再次改写。

2026-10-22 的当前单模型训练记录位于 `resnet18_224_weighted_bce/训练记录_20261022_155309_084045.log`，共训练 5 轮，最佳第 4 轮，验证 Macro-AUROC 为 `0.75005059`。与之配套的模型在 `submission/model/best_model.pth`、配置在 `submission/model/config.json`；用户反馈官网提交成绩为 **69.76**。这是官网成绩，不等同于本地验证 AUROC；历史 72 分对应旧权重。

双模型训练记录保存在 `dual_resnet18_efficientnet_b0/` 下。2026-10-23 有一份 CPU 环境的**未完成第一轮**记录；它不代表已训练完成，也没有新的双模型 PTH、官网成绩或对应提交 CSV。2026-10-23 新规程版代码改为对第二模型采用来源可核验的 ImageNet-1K 自然图像权重，并在运行前校验哈希；新旧代码的训练记录不得混作同一次实验。训练成功后 `best_dual_model.pth` 与 `dual_config.json` 将与旧单模型文件并存，切勿把上述 69.76 分归到双模型。

## 2026-10-26 导入的两次已完成训练

此前“没有新双模型”的记载是 2026-10-23 当时状态。随后从用户提供的 `model.zip` 与 `jitiaosai_xiongpian-main.zip` 核实并导入了真实参数及原始日志：

| 训练 | 记录 | 最佳轮 | 独立 valid Study Macro-AUROC | 参数 | 官网评分证据 |
|---|---|---:|---:|---|---|
| ResNet18 + EfficientNet-B0 | `dual_resnet18_efficientnet_b0/训练记录_20261024_001614_072975.*` | 9 | 0.77906962 | `submission/model/best_dual_model.pth` | `submission (2).csv` 与当前 `submission/submission.csv` SHA-256 相同；截图为 **73.51** |
| ConvNeXt-Tiny 单模型 | `single_convnext_tiny/训练记录_20261025_014837_803617.*` | 4 | 0.78335870 | `submission/model/single_convnext_tiny/best_model.pth` | 单模型文件未见已评分证据；不能把 69.76 归给它 |

另有 `submission/results/submission_20261025_69_76.csv`，与用户下载的 `submission (3).csv` 哈希相同，截图为 **69.76**；它不是上述 73.51 分默认文件。`submission/submission_joint.csv` 是三模型验证选择融合权重的实验输出，验证 Macro-AUROC 0.79054541，但没有对应官网成绩记录。官网分数与本地 AUROC 口径不同，不能相互代替。

两次日志共同显示过拟合：双模型中的 ResNet18 训练准确率到第 12 轮达到约 0.977，但验证 AUROC 从第 5 轮的约 0.754 下降到约 0.705；ConvNeXt 的验证 AUROC 在第 4 轮 0.7834 达峰，第 9 轮降到约 0.7578。因此后续优化先从已有最佳权重续训、降低 ConvNeXt 续训学习率，并继续严格按独立 valid 的 Study Macro-AUROC 保存，不能凭训练损失或增加轮数声称提升到 0.80。新方案尚未训练，目标值须由用户后续实测。
