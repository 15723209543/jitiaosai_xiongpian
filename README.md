# 胸片多标签分类竞赛项目

本仓库用于 2026 年第八届全国高校计算机能力挑战赛胸片赛题。各提交目录均按《比赛参赛规则》附录 A 组织：`code/`（`train.py`、`predict.py`、`model.py`、`utils.py`、`requirements.txt`）、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`模型核验材料与数据申明清单.xlsx`、`submission.csv`。

| 目录 | 方案 | 官网分数 |
|---|---|---:|
| `submission/` | DenseNet121 + EfficientNet-B0 双模型，独立验证集选择 | 74.02 |
| `submission2/` | EfficientNet-B3、ConvNeXt-Tiny-384、DenseNet121-384 三模型融合；已从最佳 ConvNeXt 权重追加两轮 | 75.75（本版） |
| `submission3/` | Swin-T 局部 + 冻结 ConvNeXt 全局分支，与现有三模型融合 | 75.73（本版） |
| `submission4/` | Study 级 ConvNeXt + 十类查询注意力头；2026-11-01 训练四轮 | 74.86（用户反馈）；valid AUC 0.80064870 |
| `submission_new/` | EfficientNetV2-S + SAM/Mixup/EMA 分阶段复现；D1、D2 各完成 7 轮，E1 完成 1/7 轮 | 两成员独立 valid 融合 AUC 0.81249559；无官网成绩 |

`submission2/` 的上一版 CSV 获用户报告的官网 **75.51** 分，已归档到 `项目文档/实验归档/历史评分结果/submission2_20261030_75_51.csv`。当前续训版独立 valid Study macro AUC 从 0.79523418 提升到 **0.79769484**；新 `submission2/submission.csv` SHA-256 为 `dbfddfd2f351cb8e5c4842f20b78bf6bd2f3b216d250557aaf2d5380adb0514f`，官网成绩 **75.75**（2026-10-31 20:06:05，提交 ID 27518）。官网成绩与本地 AUC 口径不同。不要把官方 `test` 用于训练或调参。

`submission3/` 的局部全局分支与上述三模型融合后，独立 valid Study macro AUC 进一步达到 **0.79779081**。其 `submission.csv` SHA-256 为 `5d6c7b380073cd5d9b771e04e3a70faa37910b25bee13cbb91feed1b40839fca`，官网成绩 **75.73**（2026-10-31 20:06:27，提交 ID 27519）。当前两份 CSV 已由用户提供的官网截图确认评分。

## 根目录

- `cxr_first/`：官方数据，包含 train、valid、test；已被 Git 忽略，不上传。
- `submission/`、`submission2/`、`submission3/`：三套已训练的提交材料；`submission4/` 已完成新方案训练并生成 CSV。只将所选目录的**内部内容**作为提交 ZIP 的根目录。
- `submission_new/`：远端新方案代码；2026-11-02 仅已核验官方 ImageNet 初始化权重，尚未形成三成员正式模型或 CSV。阶段检查点存放在 `项目文档/训练记录/submission_new/`，不属于正式提交包。
- `项目文档/实验归档/`：历史评分文件和旧实验材料。
- `项目文档/相关文档/`：方案、论文核验、规则解释和历史说明。
- `项目文档/训练记录/`：训练日志与候选配置。
- 根目录两份 PDF：赛事原始规则；以赛事官网最新规则为准。

2026-10-30 的历史 `submission3` 为 train+valid 合并训练、同集 AUC 仅观察的实验；历史 `submission4` 为 80% 抽样/互斥留出实验，其官网得分 72.38。两套旧方案的原始文件分别在 [submission3 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission3-20261030) 和 [submission4 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission4-20261030) 的 ZIP 中。实验记录保留在 `项目文档/`。当前主分支重新创建的 `submission3/` 是 2026-10-31 的 Swin 新实验，与历史同名归档不是同一方案；详见 [新方案说明](项目文档/相关文档/2026-10-31-submission3-局部全局融合方案.md)。

## 运行

在赛事指定的 Python / PyTorch 环境中，先阅读对应目录的 `code/requirements.txt` 和 `项目文档/相关文档/` 下的方案；从仓库根目录运行，例如：

```powershell
python submission2/code/predict.py
python submission2/cost.py pictures_100 pictures_5
```

`predict.py` 会覆盖该目录的 `submission.csv`；重跑前请备份已评分 CSV，并确认模型、配置与 CSV 对应。训练时先核对 GPU 空闲显存，避免影响其他任务。训练日志写入 `项目文档/训练记录/`。本项目仅用于竞赛研究，不用于临床诊断。

2026-11-01：`submission4` 使用官方 train 18,513 Study 训练四轮、独立 valid 859 Study 选模；最佳第 4 轮 Study macro AUC **0.80064870**，高于当前 `submission3` 的 0.79779081。其 `submission.csv` 含 1,414 Study / 14,140 行，SHA-256 为 `0469d2934345d44b962e4abd607e34f0d7d585f965a4bc5d12ae344b6c2789c8`；官网成绩由用户反馈为 **74.86**，低于 submission2 的 75.75；详见 2026-11-01 评分记录。

2026-11-02：阶段候选 CSV 已按提交目录结构复制到 `submission_new/submission.csv`，原始候选保存在 `项目文档/训练记录/submission_new/开发候选/D1_D2_epoch7_ensemble_candidate.csv`（1,414 Study / 14,140 行）。它由 D1、D2 两成员等权融合生成，独立 valid Study macro AUROC 0.81249559；不代表原报告三成员最终 78.01 分模型。详见 `项目文档/相关文档/2026-11-02-submission-new-8GB分阶段复现记录.md`。

`submission_new/submission.csv` 是可供试分的两成员阶段预测文件；`submission_new/model/` 尚无可发布的对应训练权重，故此目录尚不构成完整可复现的三成员模型提交包。
