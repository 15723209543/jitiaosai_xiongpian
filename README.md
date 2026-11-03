# 2026 胸片多标签分类竞赛

## 当前提交

`submission/` 是唯一正在维护的提交目录，按比赛附录 A 放置 `code/`、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`submission.csv` 和模型核验表。2026-11-02 官网提交 ID **29697**，用户提供的截图显示得分 **77.70**。CSV 的 SHA-256 为 `b9fd32eec9e6f754e6658de29a2f2c4694f74ae311a2cf1b9e27af6a6a79b8d8`。

当前模型为两个独立 EfficientNetV2-S 成员 D1、D2，各用赛方 train 的 18,513 Study 训练 7 轮，在独立 official valid 859 Study 上选最佳 EMA；两成员等权融合的 Study macro AUC 为 **0.81249559**。`model/model.pt` 含两份部署权重，约 163 MB；加上官方 ImageNet 预训练权重约 250 MB，低于 500 MB。重跑 test 时与已评分 CSV 的概率最大绝对差约 1e-10。官网分数、独立 valid AUC 与预测概率是不同指标，不可互换。

## 后续复现

用户提供的第 1–21 轮报告所述最高 78.01 分方案为 D1、D2、E1 三成员各 7 轮，并在开发配方锁定后从 ImageNet 独立初始化、将赛方 train+valid 的 19,372 Study 全量重训。2026-11-03 已将 E1 独立开发训练完成至第 10 轮；最佳是第 7 轮，分支 AUC **0.80587840**。D1+D2+E1 等权融合的独立 valid AUC **0.81157789**，低于现有 D1+D2 的 **0.81249559**，因此正式模型与已获 77.70 分 CSV 保持不变。未获得报告原始权重，三成员全量重训尚未完成，不能声称复现了 78.01 分。

本地可续训检查点位于 `项目文档/训练记录/submission/检查点/`（Git 忽略）。若继续复现报告的最终阶段，应从 ImageNet 权重独立初始化三个成员，再对赛方 train+valid 全量训练；届时 valid 已参与训练，不能再将其 AUC 当作独立验证指标。隐藏 test 只用于锁定模型后的预测，不用于调参。今日分轮结果见 `项目文档/训练记录/submission/2026-11-03_E1开发训练结果.md`。

## 旧版归档

此前的 `submission`、`submission2`、`submission3`、`submission4` 已各自完整打包为 ZIP，存放于 [GitHub Release V1.18.5](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/V1.18.5)；四份资产的远端大小与 SHA-256 已逐一核对，清单见 `项目文档/实验归档/Release_V1.18.5/manifest.json`。项目根目录只保留当前提交目录、被 Git 忽略的官方数据 `cxr_first/`、项目文档、两份比赛 PDF、README 及 Git 配置。

原定执行命令与晋升标准见 `项目文档/相关文档/2026-11-03_三成员完整复现执行计划.md`。当前 `cost.py` 使用 5 张预热图、100 张测量图重复 3 轮，单图端到端平均 **79.946 ms**（RTX 5060，CUDA）。
