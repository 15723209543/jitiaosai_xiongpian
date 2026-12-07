# 2026 全国高校计算机能力挑战赛 · 人工智能赛道（胸片多标签肺部病灶识别）

> **当前版本**：`v2.6.4`（国赛终极提交定稿版：全 SAM 原生 `448px` 六模型异构集成 + `MV-MLDecoder` 同检查正侧位跨注意力 + `Two-Way Loss` + `MixStyle` + 5 折嵌套袋装逐病灶专长融合；零泄漏决赛域 **`FINALS_700 = 64.32%`** / `Macro-AUC = 82.32%`，全量 `ALL_1559 = 62.28%`，纯 GPU 6 模型合并推理耗时仅 **`~35 ms`**，模型体积 `371.13 MB <= 500 MB`）  
> **版本演进**：`v2.1.1` (59.06) → `v2.2.1` (61.18) → `v2.2.2–v2.2.6` → `v2.3.1` (**61.80** 历史线上最高分底座) → `v2.4.1` (61.74 / 61.66) → `v2.6.1` (61.80 回退锚点) → `v2.6.2` (`FINALS_700=64.11%`) → `v2.6.3` (全量 28,072 样本 5 折交叉验证) → **`v2.6.4` (终极全 SAM 六模型 + 逐病灶专长融合定稿版，`FINALS_700=64.32%`)**  
> **交接文档**：请下一个 AI 首先阅读 [国赛文件/AI_HANDOFF.md](国赛文件/AI_HANDOFF.md)

## 仓库目录结构

- **`国赛文件/`**（当前主线，对应终极提交版 `v2.6.4` 原生 448px 全 SAM 六模型集成：`v2s448_sam_s3`、`d2_finals_asl_rank`、`d1_finals_asl_rank`、`effv2m_stage2`、`cns448_sam_s2`、`convnext_tiny_stage2`）
  - `国赛文件/AI_HANDOFF.md`：交接与优化路线说明
  - `国赛文件/cxr_finals/`：**61.80 分最高分基准底座**（6 成员混分辨率 `448px/384px` FP16 集成：`d2_finals_asl_rank`、`d2_csra448`、`d1_finals_asl_rank`、`convnext_tiny_stage2`、`cns_distill448`、`effv2m_stage2`；代码层已支持 `MLDecoderHead`、`MVMLDecoderHead`、CVPR23 `TwoWay` 及多家族主干，用于 `v2.6.x` 迭代）
  - `国赛文件/cxr_national/`：52.57 分轻量 MobileNetV3-Small 快速基线（含 Git LFS 托管权重与训练日志）
  - `国赛文件/国赛要求/`：官方国赛规则 PDF、赛题说明 MD、`predict_and_cost.py` 与核验清单原版模板（未改动）
- **`省赛文件/`**（历史归档，对应版本 `v1.26.1` / 原 `v1.25.1` 省赛二等奖 77.95 分）
  - 完整保留省赛提交目录 `submission/`、文档 `说明文档/` 与 `项目文档/`、`report.md` 及赛事规则 PDF。
- **本地数据集目录（已通过 `.gitignore` 屏蔽，不上传仓库）**
  - `cxr_first/`（省赛数据集）
  - `人工智能_决赛/`（国赛新增数据集）
