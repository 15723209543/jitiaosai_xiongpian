# 2026 胸片多标签分类竞赛

## 当前正式提交：官网 77.93 分（拟记录于 V1.23.2）

`submission/submission.csv` 已恢复为 2026-11-07 用户报告官网 **77.93** 分的 CSV，SHA-256 为 `5461376698005aa058323bfcc9d29f87471b739fdbcba4e19da1d938f6c6b1cd`。`submission/model/` 保留此前三成员模型；配置中 `77.92` 与独立 official valid 的 859 Study macro AUC **0.81464334** 是旧模型记录，不能当成 77.93 分 CSV 的新验证结果。

2026-11-09 异构 ConvNeXt 替换 E1 的候选虽然在独立 valid 上达到 **0.81795832**，用户报告官网得分 **77.91**。该 CSV 已归档至 `项目文档/实验归档/历史评分结果/submission_20261109_77_91.csv`，正式路径保留 77.93 分 CSV。训练和患者折外对照见 `项目文档/相关文档/2026-11-07_CCF-A异构融合与患者折验证.md`。

2026-11-06 E1 第 25 轮权重平均候选的本地融合 valid AUC 虽提高到 **0.81767707**，官网提交 ID 34322 的成绩为 **77.82**，低于 77.92，因此未保留在正式目录。该版本的 CSV 已归档至 `项目文档/实验归档/历史评分结果/submission_20261106_77_82.csv`，模型与配置仍在本机训练候选目录；完整记录见 `项目文档/训练记录/submission/2026-11-06_E1权重平均与候选提交.md`。新旧两份正式文件均未使用隐藏 test 标签调参。

## 训练与历史背景

`submission/` 是唯一正在维护的提交目录，按比赛附录 A 放置 `code/`、`model/`、`pretrain_model/`、`licenses/`、`cost.py`、`submission.csv` 和模型核验表。2026-11-05 三成员 CSV 的官网成绩为 **77.92**（提交 ID 32912）。此前 77.63、77.71 和本次 77.82 分 CSV 均已归档在 `项目文档/实验归档/历史评分结果/`。

当前模型为三个 EfficientNetV2-S 成员：D1 0.54、D2 0.36、E1 0.10。训练仅使用赛方 train 的 18,513 Study，在独立 official valid 的 859 Study 上比较，Study macro AUC **0.81464334**，较上一正式模型 **0.81337946** 提升。用户报告官网分数由 77.63 升至 77.92。模型和配置哈希见提交目录核验表，今日训练见 `项目文档/训练记录/submission/2026-11-05_三成员训练与官网77.92.md`。

## 后续复现

用户提供的第 1–21 轮报告所述最高 78.01 分方案为 D1、D2、E1 三成员各 7 轮，并在开发配方锁定后从 ImageNet 独立初始化、将赛方 train+valid 的 19,372 Study 全量重训。当前本机方案仅用官方 train 更新权重并以独立 official valid 选模，不等同于该全量重训方案；未获得报告原始权重，不能声称复现了 78.01 分。

本地可续训检查点位于 `项目文档/训练记录/submission/检查点/`（Git 忽略）。若继续复现报告的最终阶段，应从 ImageNet 权重独立初始化三个成员，再对赛方 train+valid 全量训练；届时 valid 已参与训练，不能再将其 AUC 当作独立验证指标。隐藏 test 只用于锁定模型后的预测，不用于调参。今日分轮结果见 `项目文档/训练记录/submission/2026-11-03_E1开发训练结果.md`。

`submission/code/train.py` 默认选择 D2 ASL 开发训练，但本机 D2 检查点已完成 23 轮；再次运行时须显式设置高于 23 的 `CXR_NEW_EPOCHS`，否则续训身份校验会拒绝。E1 权重平均实验的独立检查点完成 25 轮，使用 `CXR_NEW_MEMBER=E1`、`CXR_NEW_INIT_MEMBER=E1`、`CXR_NEW_SELECTION=ensemble3`、`CXR_NEW_WEIGHT_SOUP=1`、`CXR_NEW_EXPERIMENT_TAG=soup20261105`。两项开发训练都不会自动覆盖正式提交；是否采用新候选，应结合独立 valid 与官网结果，避免把一次 valid 提升视为确定的官网提升。

## 旧版归档

此前的 `submission`、`submission2`、`submission3`、`submission4` 已各自完整打包为 ZIP，存放于 [GitHub Release V1.18.5](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/V1.18.5)；四份资产的远端大小与 SHA-256 已逐一核对，清单见 `项目文档/实验归档/Release_V1.18.5/manifest.json`。

原定执行命令与晋升标准见 `项目文档/相关文档/2026-11-03_三成员完整复现执行计划.md`。提交耗时测试的历史结果及环境差异见训练记录；本机结果不能替代赛方指定硬件的最终判定。
