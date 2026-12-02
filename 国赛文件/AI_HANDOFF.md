# AI 交接与后续优化指南（Next AI Handoff）

> **当前基线版本**：`v1.26.1`（国赛第一次有效提交，2026-12-02，官网得分 **59.06**）  
> **提交记录**：官网提交 ID `5735`（`徐培智_提交材料.zip`）  
> **远程仓库**：`https://github.com/15723209543/jitiaosai_xiongpian`  
> **国赛最终截止时间**：`2026-12-07 23:59`

---

## 一、当前项目状态与版本说明（v1.26.1）

### 1. 本次推送版本与得分对照
| 提交 ID | 提交文件名 | 对应目录 / 方案 | 官网分数 | 说明 |
|---|---|---|---|---|
| `5735` | `徐培智_提交材料.zip` | `cxr_finals/`（EfficientNetV2-S 双成员 `D1/D2 @ 384×384`） | **59.06** | **当前最高分基线（v1.26.1）**；仅使用省赛 `18,513` Study 训练，尚未融合国赛新增 `8,000` Study |
| `5737` / `5739` | `队长名_提交材料.zip` | `cxr_national/`（MobileNetV3-Small `@ 224×224`） | `52.57` | 纯 CPU 快速跑通版（15,001 图，3 epochs，验证集 `MainScore=0.5344`） |
| `5741` | `队长名_提交材料.zip` | 官方内置 `CXRDemoNet` | `35.29` | 随机权重对照基准 |

### 2. 仓库目录结构（关键目录）
- **`国赛文件/cxr_finals/`（核心主线：59.06 分继续优化底座）**
  - `code/model.py`：内置 6 个合规 ImageNet-1K 主干（`efficientnet_v2_s`、`efficientnet_v2_m`、`convnext_tiny`、`convnext_small`、`swin_v2_t`、`densenet121`，均为 BSD-3-Clause）、`StudyEnsemble`、`Conv2d+BN` 折叠 + FP16 + `channels_last` 推理优化。
  - `code/train/train.py` & `code/train/engine.py`：支持 `patient_kfold` 与 `official` 两种模式、SAM (`sam_rho=0.05`)、EMA (`0.999`)、Study MixUp、多损失函数（`bce_weighted` / `asl` / `focal` / `twoway`）。**已升级支持**：
    - `--init_model_pt` & `--init_member`：直接加载 `国赛文件/cxr_finals/model/model.pt` 中的 `D1`/`D2` 继续微调；
    - `--freeze_until`：冻结骨干前 `N` 个 stage 以加速增量微调；
    - `--max_train_studies`：优先保留国赛新增 8,000 Study 与 1–4 稀有类别 Study；
    - `--num_threads`：控制 CPU 线程数。
  - `code/train/evaluate_oof.py`：OOF / 验证集评估、组融合权重搜索（`--search_weights`）、温度缩放校准（`--fit_temp`）、FP16 部署包导出（`--save_fp16`）。
  - `code/utils/data.py`：已修复 Windows 中文路径（`人工智能_决赛`）`cv2.imread` 读图失败问题（自动走 `np.fromfile` + `cv2.imdecode`）。
  - `code/utils/metrics.py`：100% 对齐国赛官方指标（$\frac{1}{2}\text{Macro-AUC} + \frac{1}{2}\text{Macro-PR-AUC}$ 与 `support-weighted-F1`，排除第 10 类）。
  - `code/predict_and_cost.py`：国赛推理与耗时脚本（与 `model.pt` + `config.json` 配套）。
  - `model/model.pt`（Git LFS 托管，`163.18 MB` FP32 双成员 `D1/D2` 权重）& `model/config.json`。
  - `evidence/` & `licenses/`：`efficientnet_v2_s-dd5fe13b.pth`（Git LFS）、上游预训练声明、BSD-3-Clause 许可证。
  - `模型核验材料与数据申明清单.xlsx`：已按国赛模板完整填写 `A1–G3`，队伍名称与队长已填（`徐培智`），仅联系手机/邮箱待补。
- **`国赛文件/cxr_national/`**：轻量 MobileNetV3-Small 快速基线（52.57 分），含完整训练日志与 Git LFS 权重。
- **`国赛文件/国赛要求/`**：官方规则 PDF、国赛公告 MD、原版 `predict_and_cost.py` 模板与核验清单模板（**严禁修改**）。
- **`省赛文件/`**：省赛历史归档（`v1.26.1` 整理，原 `v1.25.1` 77.95 分）。
- **数据集（本地存放，Git 已忽略，禁止推送）**：
  - 省赛数据集：`cxr_first/train`（18,513 Study / 30,344 图）、`cxr_first/valid`（859 Study / 1,422 图）、`cxr_first/test`（1,414 Study / 2,218 图）
  - 国赛新增数据集：`人工智能_决赛/train`（8,000 Study / 13,101 图）、`人工智能_决赛/valid`（700 Study / 1,146 图）

---

## 二、下一个 AI 接下来要干什么（优化路线图）

> **首要背景**：  
> 1. `v1.26.1`（59.06 分）的 `D1` 和 `D2` 仅在**省赛 18,513 个 Study** 上训练过，**完全没有见过国赛新增的 8,000 个训练 Study**（不同设备/患者/病灶分布），且其原始 `Gate=0.5` 未针对国赛加权 F1 与 PR-AUC 校准。  
> 2. **硬件提示**：当前这台本地机器只有 **14 核 CPU（无 NVIDIA GPU）**。`EfficientNetV2-S @ 384×384` 在纯 CPU 上全量微调仅约 `0.49 img/s`（冻结前 6 层 `freeze_until=6` 约 `0.96 img/s`）。如果用户切换到了带 NVIDIA GPU 的算力环境（如 AutoDL / RTX 4090 / T4），可全量高效训练；若仍在纯 CPU 环境，请结合 `--freeze_until 6`、`--sam_rho 0` 与 `--max_train_studies` 控制训练时长。

### 优先级 1：基线验证与阈值/温度校准（无训练快速收益）
1. 在**全量国赛合并验证集**（`cxr_first/valid` + `人工智能_决赛/valid`，共 `1,559` 个 Study / `2,568` 张图）上评估当前 `cxr_finals/model/model.pt`（`D1 + D2`）的 `MainScore`、`Macro-AUC`、`Macro-PR-AUC` 与逐类 `AP`（1~9 类），明确短板类别。
2. 利用独立验证集 `1,559` Study 搜索最优单阈值 `GATE_THRESHOLD`（当前 `config.json` 与 `predict_and_cost.py` 写死为 `0.5`）并尝试单折/验证集标量温度校准 `T`（注意严格遵守验证集隔离，不将验证集并入参数更新）。

### 优先级 2：基于 `D1 / D2` 在省赛+国赛全量训练集继续微调（预期最大提分点）
- **为什么用 `--mode official`**：`D1` 与 `D2` 在省赛训练时已经见过 `cxr_first/train`，因此继续微调它们时，**严禁**把 `cxr_first/train` 混入 K-fold 验证折（否则会违反《国赛比赛参赛规则》第二条样本隔离原则！）。必须使用 `--mode official`，仅用 `train`（`26,513` Study）更新参数，用从未参与过训练的官方 `valid`（`1,559` Study）做早停与选模！
- **损失函数优化**：国赛主指标 50% 权重为 `Macro-PR-AUC`，`D1/D2` 之前主要针对省赛 AUC 优化。继续微调时建议对比 `asl`（`--loss asl`，默认 `gamma_neg=2.0, gamma_pos=0.0, clip=0.02`）与 `bce_weighted`（`--loss bce_weighted`），重点拉高 `1~4` 罕见类别的 `AP`。
- **GPU 上推荐继续微调命令**（以 `D1` 为例，在仓库根目录执行）：
```bash
python 国赛文件/cxr_finals/code/train/train.py \
  --mode official \
  --train_pairs cxr_first/train.csv:cxr_first/train 人工智能_决赛/train.csv:人工智能_决赛/train \
  --val_pairs cxr_first/valid.csv:cxr_first/valid 人工智能_决赛/valid.csv:人工智能_决赛/valid \
  --arch efficientnet_v2_s \
  --init_model_pt 国赛文件/cxr_finals/model/model.pt \
  --init_member D1 \
  --loss asl \
  --epochs 6 \
  --head_lr 2e-4 --backbone_lr 5e-5 \
  --run_name d1_finals_cont \
  --out_dir 国赛文件/cxr_finals/work_dirs/d1_finals_cont
```
（同理对 `--init_member D2` 执行一次，再运行 `python 国赛文件/cxr_finals/code/train/evaluate_oof.py --ckpts ... --search_weights --fit_temp --save_fp16 --export_dir ...` 导出 FP16 `model.pt` 与 `config.json`。）
- **纯 CPU 上可行方案**（若无 GPU，可加 `--freeze_until 6 --sam_rho 0 --max_train_studies 10000 --max_train_views 1 --epochs 2`，优先覆盖全部 `8,000` 国赛新增 Study + `2,000` 省赛罕见类回放，单轮约 2.5–3 小时）。

### 优先级 3：从头训练全量 3-Fold 异构集成（冲高分）
若有 GPU 算力，推荐用 `patient_kfold` 在全部官方带标签数据（`train + valid` 共 `28,072` Study，注意按 `Subject_id` 严格患者分组 K-fold 隔离！）从合规 ImageNet-1K 预训练权重重新训练多骨干异构 3 折模型：
- 骨干组合推荐：`efficientnet_v2_s` + `convnext_tiny`（或 `swin_v2_t`），配合 `evaluate_oof.py --groups ... --search_weights --fit_temp --save_fp16`。
- 严格校验：**解压后推理权重文件合计 `≤ 500 MB`**（FP16 导出通常约 140–220 MB），**官方 T4 单 Study 端到端耗时 `≤ 100 ms`**（尽量控制在 2~3 个成员以内以防超时）。

---

## 三、血泪避坑清单（必须遵守）

1. **官网 `requirements.txt` 坑**：**绝对不要写 `opencv-python` 或 `opencv-contrib-python`**！官方评测镜像 `compete:3.0` 缺少 `libxcb.so.1`，安装 `opencv-python` 会覆盖镜像自带 headless `cv2` 并直接报错 `ImportError: libxcb.so.1`。保持 `cxr_finals/code/requirements.txt` 不声明额外包（仅注释）或仅声明纯 Python 包。
2. **每日提交限制**：每天成功出分 1 次即锁定当天额度（报错可重复提交）；最终截止 `2026-12-07 23:59`；上传压缩包命名格式为 `徐培智_提交材料.zip`，且 **不要** 在 Windows 下解压再右键压缩外层文件夹（必须保证 `code/`、`model/`、`evidence/`、`licenses/`、`模型核验材料与数据申明清单.xlsx` 直接在压缩包第一层）。
3. **规则红线**：
   - 严禁使用外部数据集（含任何医学与非医学外部数据集）、医学预训练权重（如 RETFound）；
   - 严禁测试集参与任何统计量估计、阈值调整或伪标签；
   - 新增骨干时，必须同步把原始预训练 `.pth` 放入 `evidence/`、更新 `evidence/upstream_pretrain_statement.md` 和 `模型核验材料与数据申明清单.xlsx`（`A1–A5`、`F1–F2`、`G4` 手机号/邮箱）。
