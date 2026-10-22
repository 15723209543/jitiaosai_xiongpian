# 当前提交目录：ResNet-18 单模型

本目录的代码来自 Git 提交 `f688907`（`v1.4.1 训练完成，提交分数72`）中的 `submission2/`，使用单个 ResNet-18，不包含五模型投票。当前模型参数已于 2026-10-22 重新训练：5 轮中第 4 轮最佳，验证 Macro-AUROC 为 `0.75005059`；用户报告本次官网提交成绩为 **69.76**。历史成绩 72 对应先前权重，不是当前权重的成绩。

## 使用

将主办方数据放在项目根目录的 `cxr_first/`。在符合 `code/requirements.txt` 的 Python 环境中，从项目根目录执行：

```powershell
python submission/code/train.py
python submission/code/predict.py
```

`train.py` 从随机初始化训练并用验证集选最佳模型，保存到 `submission/model/best_model.pth` 和 `submission/model/config.json`。**重新运行训练会覆盖当前得分 69.76 的权重**；只想复现提交 CSV 时不要先训练，直接运行 `predict.py`。预测读取测试集，输出 `submission/results/submission.csv`。同一 Study 的图片先聚合，再为类别 1—10 各写一行概率（每个 Study 10 行）。

仓库中的 CSV 是本次训练后生成的结果，共 1,414 个 Study、14,140 行。重新预测前请核对测试数据版本和输出行数。官网成绩来自用户反馈，不能由本地验证指标直接推断。

详细参数和调试说明见 [ResNet调参说明.md](ResNet调参说明.md)。
