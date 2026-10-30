# 历史 submission README（截至 2026-10-22）

# 当前提交目录：ResNet18 + EfficientNet-B0 双模型代码

当前代码已改为两种独立网络：ResNet18 从本目录已有的单模型权重热启动，EfficientNet-B0 从零初始化。两者在同一批完整训练图片上分别反向传播、各自保存验证 AUROC 最好的参数；每轮还在 Study 级验证概率上选择融合权重，以融合 Macro-AUROC 判断是否保存新的双模型参数。两个网络都不下载外部预训练权重。

图片仍缩放到 224×224 输入网络，不作裁剪；训练增强仅轻微调整亮度和对比度，已经取消可能移动胸片边缘的随机仿射。

**双模型代码尚未正式训练，不能把现有 `results/submission.csv` 当成双模型结果。** 现有 `model/best_model.pth` 与 `model/config.json` 是 2026-10-22 训练的旧版 ResNet18：本地验证 Macro-AUROC 为 `0.75005059`，用户报告的官网成绩为 **69.76**；现有 CSV 也对应这版单模型。历史得分 72 对应更早的权重，不是当前权重的成绩。

## 使用

将主办方数据放在项目根目录的 `cxr_first/`。在符合 `code/requirements.txt` 的 Python 环境中，从项目根目录执行：

```powershell
python submission/code/train.py
python submission/code/predict.py
```

先运行 `train.py`，它会在训练前验证两个初始模型，之后每轮显示两个模型各自的训练 loss/准确率、验证 loss/AUROC/F1、与自身最佳 AUROC 的对比，以及融合后的 AUROC、权重和是否更新。默认最多 12 轮，融合 AUROC 连续 5 轮不提升则早停；训练全过程不会写提交 CSV。若当前环境只支持 CPU，会提示建议使用 GPU；两个模型会比旧单模型耗时更长。

仅当融合验证 AUROC 超过训练前基线以及已有双模型记录时，训练才写或更新 `submission/model/best_dual_model.pth`、`submission/model/dual_config.json`；若未超过基线且此前没有双模型文件，训练会明确报错，不会冒充已取得提升。旧版 `best_model.pth`/`config.json` 始终保持不变。**只有双模型参数文件生成后，才运行 `predict.py`**；它读取新权重和测试集，将每张图片分别输入两模型，同一 Study 内先平均概率，再按验证集选出的权重融合，输出 `submission/results/submission.csv`。四列依次为 `Subject_id,Study_id,Predict_class,Probability`，每个 Study 的类别 1—10 均各写一行，不按 0.5 删除行。预测会覆盖现有旧版 CSV，提交前务必核对输出行数。

仓库中的旧版 CSV 共 1,414 个 Study、14,140 行。重新预测前请核对测试数据版本和输出行数。官网成绩来自用户反馈，不能由本地验证指标直接推断；新模型的实际 AUROC 和单图推理时间仍需在正式训练及符合规程的设备上测量。

旧单模型的历史参数见 [ResNet调参说明.md](ResNet调参说明.md)；新设计与论文依据见 [2026双模型设计.md](../项目文档/相关文档/2026双模型设计.md)。轻量自检可运行 `python -m unittest discover -s submission/code -p test_dual.py -v`，它仅生成临时合成图片，不触碰正式训练集或现有提交 CSV。
