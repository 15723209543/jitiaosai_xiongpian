# 2026 全国高校计算机能力挑战赛 · 人工智能赛道（胸片多标签肺部病灶识别）

> **当前版本**：`v2.6.3`（已完成全量 `28,072` 检查 / `8,700` 决赛域检查的严格患者隔离 5 折交叉验证与全量折外 OOF 教师构建，并完成逐病灶专长融合权重 `class_member_weights` 推理设备同步加固）  
> **版本演进**：`v2.1.1` (59.06) → `v2.2.1` (61.18) → `v2.2.2–v2.2.6` → `v2.3.1` (**61.80** 最高分底座) → `v2.4.1` (61.74 / 61.66) → `v2.6.1` (61.80 回退锚点) → `v2.6.2` (`FINALS_700=0.64114`) → **`v2.6.3` (全量 28,072 样本 5 折交叉验证集齐，正在推进 `v2.6.4` OOF 多教师 + SAM 终极微调)**  
> **交接文档**：请下一个 AI 首先阅读 [国赛文件/AI_HANDOFF.md](国赛文件/AI_HANDOFF.md)

## 仓库目录结构

- **`国赛文件/`**（当前主线，对应 `v2.6.2` 原生 448px 六模型升级版：`v2s448_r2`、`d2_finals_asl_rank`、`d1_finals_asl_rank`、`effv2m_stage2`、`cns448_mv_soup`、`convnext_tiny_stage2`）
  - `国赛文件/AI_HANDOFF.md`：交接与优化路线说明
  - `国赛文件/cxr_finals/`：**61.80 分最高分基准底座**（6 成员混分辨率 `448px/384px` FP16 集成：`d2_finals_asl_rank`、`d2_csra448`、`d1_finals_asl_rank`、`convnext_tiny_stage2`、`cns_distill448`、`effv2m_stage2`；代码层已支持 `MLDecoderHead`、`MVMLDecoderHead`、CVPR23 `TwoWay` 及多家族主干，用于 `v2.6.x` 迭代）
  - `国赛文件/cxr_national/`：52.57 分轻量 MobileNetV3-Small 快速基线（含 Git LFS 托管权重与训练日志）
  - `国赛文件/国赛要求/`：官方国赛规则 PDF、赛题说明 MD、`predict_and_cost.py` 与核验清单原版模板（未改动）
- **`省赛文件/`**（历史归档，对应版本 `v1.26.1` / 原 `v1.25.1` 省赛二等奖 77.95 分）
  - 完整保留省赛提交目录 `submission/`、文档 `说明文档/` 与 `项目文档/`、`report.md` 及赛事规则 PDF。
- **本地数据集目录（已通过 `.gitignore` 屏蔽，不上传仓库）**
  - `cxr_first/`（省赛数据集）
  - `人工智能_决赛/`（国赛新增数据集）
