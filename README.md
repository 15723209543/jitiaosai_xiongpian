# 胸片多标签分类竞赛项目

本仓库用于 2026 年第八届全国高校计算机能力挑战赛胸片赛题。正式提交材料见 `submission/` 与 `submission2/`，两者均按《比赛参赛规则》附录 A 组织：`code/`（`train.py`、`predict.py`、`model.py`、`utils.py`、`requirements.txt`）、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`模型核验材料与数据申明清单.xlsx`、`submission.csv`。

| 目录 | 方案 | 官网分数 |
|---|---|---:|
| `submission/` | DenseNet121 + EfficientNet-B0 双模型，独立验证集选择 | 74.02 |
| `submission2/` | EfficientNet-B3、ConvNeXt-Tiny-384、DenseNet121-384 三模型融合，独立验证集选择 | 75.51（用户报告） |

`submission2/` 是目前最高分提交。其独立 valid Study macro AUC 为 0.79523418；官网成绩与本地 AUC 口径不同。`submission2/submission.csv` SHA-256：`5ce23c373e465b1875b58c8cc94779e4b91dcb179e18d6750d82aa64f81de00f`。不要把官方 `test` 用于训练或调参。

## 根目录

- `cxr_first/`：官方数据，包含 train、valid、test；已被 Git 忽略，不上传。
- `submission/`、`submission2/`：两套可独立使用的官方结构提交材料。只将所选目录的**内部内容**作为提交 ZIP 的根目录。
- `项目文档/实验归档/`：历史评分文件和旧实验材料。
- `项目文档/相关文档/`：方案、论文核验、规则解释和历史说明。
- `项目文档/训练记录/`：训练日志与候选配置。
- 根目录两份 PDF：赛事原始规则；以赛事官网最新规则为准。

历史 `submission3` 为 train+valid 合并训练、同集 AUC 仅观察的实验；历史 `submission4` 为 80% 抽样/互斥留出实验，其官网得分 72.38。两者已经从主分支移出，原始文件分别在 [submission3 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission3-20261030) 和 [submission4 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission4-20261030) 的 ZIP 中。实验记录保留在 `项目文档/`。

## 运行

在赛事指定的 Python / PyTorch 环境中，先阅读对应目录的 `code/requirements.txt` 和 `项目文档/相关文档/` 下的方案；从仓库根目录运行，例如：

```powershell
python submission2/code/predict.py
python submission2/cost.py pictures_100 pictures_5
```

`predict.py` 会覆盖该目录的 `submission.csv`；重跑前请备份已评分 CSV，并确认模型、配置与 CSV 对应。训练时先核对 GPU 空闲显存，避免影响其他任务。训练日志写入 `项目文档/训练记录/`。本项目仅用于竞赛研究，不用于临床诊断。
