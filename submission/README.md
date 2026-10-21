# 当前提交目录：历史最高得分单模型

本目录从 Git 提交 `f688907`（`v1.4.1 训练完成，提交分数72`）中的 `submission2/` 恢复。该版本是单个 ResNet-18 模型，不包含五模型投票。恢复时只保留得分对应的 224×224 加权 BCE 实验；为了沿用当前提交目录，模型与结果集中到固定路径，算法代码和模型参数没有重训。

## 使用

将主办方数据放在项目根目录的 `cxr_first/`。在符合 `code/requirements.txt` 的 Python 环境中，从项目根目录执行：

```powershell
python submission/code/train.py
python submission/code/predict.py
```

`train.py` 从随机初始化训练并用验证集选最佳模型，保存到 `submission/model/best_model.pth` 和 `submission/model/config.json`。**重新运行训练会覆盖这份历史得分 72 的权重**；只想复现提交 CSV 时不要先训练，直接运行 `predict.py`。预测读取测试集，输出 `submission/results/submission.csv`。同一 Study 的图片先聚合，再为类别 1—10 各写一行概率（每个 Study 10 行）。

仓库中的 CSV 是当时提交的历史结果；重新预测前请核对测试数据版本和输出行数。得分 72 来自历史提交记录，不表示后续重训或重新提交必然得到同样分数。

详细参数和调试说明见 [ResNet调参说明.md](ResNet调参说明.md)。
