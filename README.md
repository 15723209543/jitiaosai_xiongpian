# jitiaosai_xiongpian / 2026年第八届全国高校计算机能力挑战赛人工智能赛道——胸片多标签肺部病灶识别

一个基于 **Python、Windows/Linux 与官方 CUDA 环境和 PyTorch、torchvision** 开发的医学图像多标签分类竞赛项目。项目主要实现以 Study 为单位的胸部 X 光图像多标签病灶分类，并支持多模型融合、模型训练与验证、批量预测与耗时核验等功能，适合作为比赛项目与算法研究参考。

> **特别说明：**本仓库是团队参加2026年第八届全国高校计算机能力挑战赛人工智能赛道胸片题的竞赛成果归档，而非独立立项的通用医学诊断软件。区域赛/省赛最终成绩为 **77.95 分（二等奖）**，国赛最终成绩为 **61.80 分（全国三等奖）**，正式获奖提交包已通过 [国赛最高分 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/v2.3.1-best-61.8) 发布。当前归档版本为 **V3.1.1**；最后一轮 V2.6.4 候选方案因超时未成功提交，不是取得国赛61.80分的已评分模型。

---

## 1. 版本与项目信息

| 项目 | 内容 |
| --- | --- |
| 中文名称 | 2026年第八届全国高校计算机能力挑战赛人工智能赛道——胸片多标签肺部病灶识别 |
| 英文名称 | jitiaosai_xiongpian |
| 整体项目版本 | **v3.1.1** |
| 当前发布版本 | **v3.1.1** |
| 代码写作日期 | 2026-12-09 |
| 发布日期 | 2026-12-09 |
| 项目类型 | 人工智能赛道竞赛赛题解决方案（医学图像多标签分类） |
| 开发环境 | Windows、Python、CUDA；国赛官方 Linux 容器 compete:3.0 |
| 编程语言 | Python 3（国赛锁定 Python 3.12） |
| 核心算法 | EfficientNetV2、ConvNeXt 等异构模型融合、Study 多视图聚合、ASL、SAM、温度校准与患者级交叉验证 |
| 运行平台 | Windows / Linux；正式国赛评测以官方 NVIDIA T4 环境为准 |
| 字符集 | UTF-8 |
| 程序入口 | `国赛文件/cxr_finals/code/predict_and_cost.py` |
| 当前状态 | 比赛结束，最终竞赛成果归档；本次文档整理未重新训练或运行评测 |

---

## 2. 项目简介

**项目背景与目标：**本项目源于2026年第八届全国高校计算机能力挑战赛人工智能赛道胸片题。团队根据主办方提供的胸部 X 光图像、标签和竞赛规则，围绕同一次检查（Study）可能对应多张图像、多个病灶标签的问题开展模型训练、验证、融合与推理优化，完成省赛及国赛阶段的提交工作。仓库地址：https://github.com/15723209543/jitiaosai_xiongpian 。

### 2.1 本次版本重点

v3.1.1 为比赛结束后的最终归档版本，保留省赛提交材料、国赛轻量基线和六成员融合候选、训练代码、模型配置、上游权重许可及模型核验清单；同时明确省赛77.95分、国赛61.80分的正式成绩与未成功提交的候选模型之间的区别；省赛及国赛正式最高分提交材料均已在 Releases 发布。README 中日期为本次文档整理日期，不代表所有代码均在该日编写。

---

## 3. 版本或子项目说明

### 3.1 省赛方案（省赛文件）

省赛最终提交 v1.25.1 获77.95分及二等奖，材料见[最终提交 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/final-submission-v1.25.1)。仓库内 `省赛文件/submission/` 是较早的77.93分 CSV 快照，不含完整模型权重；其配置中的77.92分记录也不等于该 CSV 的成绩。该阶段以 EfficientNetV2-S 三成员融合等方案为主要研究路线，预测和计时入口分别为 `submission/code/predict.py` 与 `submission/cost.py`。

### 3.2 国赛方案（国赛文件）

`cxr_finals/` 保存国赛主线的训练、评估与推理代码，当前 `model/config.json` 明确标记 v2.6.4，配置为 EfficientNetV2-S 三成员、EfficientNetV2-M、ConvNeXt-Small、ConvNeXt-Tiny 六成员组合，分别采用384或448像素输入、FP16权重与逐类别融合；该候选最终未成功提交。`cxr_national/` 是224像素 MobileNetV3-Small 轻量基线，历史线上成绩52.57分。国赛正式最终成绩61.80分来自 v2.3.1 的六成员混分辨率（384/448像素）FP16集成方案，并非当前候选配置的重新评测结果。复现正式获奖方案应下载 [v2.3.1-best-61.8](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/v2.3.1-best-61.8) 中的 `v2.3.1_61.80_submission.zip`（931,318,815 字节），该资产于2026-12-09发布。

---

## 4. 已实现功能

### 4.1 基础功能

支持官方胸片数据及元数据读取、Study 分组、图像预处理、多标签模型训练、患者分组交叉验证、独立验证、融合模型评估、FP16部署权重导出、全量预测、预测 CSV 生成和计时结果输出。

### 4.2 设置与配置

国赛训练脚本通过命令行及 JSON 配置管理骨干网络、分类头、输入尺寸、训练轮数、学习率、批量大小、损失函数、SAM、EMA、MixUp、数据划分等参数；国赛推理使用 `model/config.json` 管理成员、各模型分辨率、温度、逐类权重与全局阈值，当前候选的 Gate 为0.53。

### 4.3 核心规则或业务功能

**训练集（train）**：用于更新模型参数，省赛为18,513个 Study，国赛合并后为26,513个 Study。**验证集（valid）**：用于独立评估、选模与校准，省赛859个 Study，国赛合并后1,559个 Study；独立验证的样本不得同时参与训练。若从合规预训练权重重新进行官方带标签数据的患者级交叉验证，则合并开发集为28,072个 Study，必须按患者划分并以折外结果评估，不得把已经用于训练的样本称为独立验证。**测试集（test）**：用于锁定模型后的预测和官方评分，省赛1,414个 Study，国赛合并后2,814个 Study；国赛新增测试数据不公开，不得用于训练、伪标签、阈值搜索或统计量估计。十类标签中第10类不参与国赛评分；不得跨 Study 或患者聚合推理。

### 4.4 计时、评分、排名或结果结算

省赛主指标为 Macro-AUC，副指标为 Macro-F1；国赛主指标为 `0.5 × Macro-AUC + 0.5 × Macro-PR-AUC`（PR-AUC 以 AP 计算），副指标为 support-weighted F1，均排除第10类。国赛计时先随机抽取5个 Study 预热，再对另外100个 Study 进行 batch=1 串行端到端计时并取算术平均；随后进行全量批量推理，输出 `submission.csv` 和 `cost.json`。官方硬件的计时与成绩以赛事平台判定为准。

### 4.5 撤销、存档与历史记录

省赛各轮实验、预测 CSV、评分记录、训练文档及历史模型包保存在 `省赛文件/项目文档/` 和 [GitHub Releases](https://github.com/15723209543/jitiaosai_xiongpian/releases)。主要可下载成果包括：[国赛61.80分 v2.3.1](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/v2.3.1-best-61.8)（`v2.3.1_61.80_submission.zip`）；[省赛77.95分 v1.25.1](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/final-submission-v1.25.1)（`final_submission_77_95_v1.25.1.zip`）；[省赛77.93分 V1.24.1](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/V1.24.1)（`submission_77.93.zip`）；[五模型历史归档 v1.25.1](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/five-model-archive-v1.25.1)（`five_model_archive_v1.25.1.zip`）；[V1.18.5 历史四份提交包](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/V1.18.5)。更早的实验另见 [submission4](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission4-20261030)、[submission3](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submission3-20261030)、[早期五模型](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-five-model-20261021) 和 [早期三个模型](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submissions-1-3-20261019)。国赛交接文档保留历史优化路线，部分叙述属于早期版本；公开 Release 资产与主分支配置须分别核对。

### 4.6 日志系统

训练记录、配置及指标保存在省赛历史训练记录目录、国赛轻量基线的 `train_logs/` 或主线训练输出目录；发布前需检查本地路径、数据标识和个人信息，避免泄露赛事数据及隐私。

---

## 5. 运行环境

国赛锁定环境为 Python 3.12、PyTorch 2.10.0、torchvision 0.25.0+cu128、CUDA 12.8、cuDNN 9、NVIDIA T4 16GB；官方配置另含8核 CPU、32GB 内存及至少100GB SSD。`国赛文件/cxr_finals/code/requirements.txt` 说明官方镜像预装 OpenCV headless、NumPy、pandas、Pillow、scikit-learn 等依赖，不额外安装覆盖镜像内置库。需另行合法取得官方数据集，并通过 Git LFS 下载仓库中的大文件权重。

---

## 6. 运行方法

### 6.1 使用命令行运行

在终端执行 `git clone https://github.com/15723209543/jitiaosai_xiongpian.git`、`cd jitiaosai_xiongpian`、`git lfs pull` 下载仓库与 LFS 权重。在仓库根目录执行 `python "国赛文件/cxr_finals/code/train/train.py" --help` 查看训练参数，执行 `python "国赛文件/cxr_finals/code/predict_and_cost.py" --help` 查看推理参数。在 `国赛文件/cxr_finals/` 目录中，准备与当前配置匹配的模型权重、官方格式图像目录与 CSV 后，执行 `python code/predict_and_cost.py --data_root /path/to/images --meta /path/to/test.csv --out_dir output --num_workers 4 --batch_size 32`；将示例路径替换为实际路径。若需复现省赛最终77.95分，请下载 [final_submission_77_95_v1.25.1.zip 对应 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/final-submission-v1.25.1) 而不是使用 Git 中的旧快照；若需复现国赛61.80分，请下载 [v2.3.1_61.80_submission.zip 对应 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/v2.3.1-best-61.8)，解压后使用其中配套代码、配置及权重，并自行准备合规数据与官方环境。不要混用不同版本的权重与配置。

### 6.2 常见运行问题

若权重文件仅有百余字节，通常是 Git LFS 指针，需安装 Git LFS 并执行 `git lfs pull`；若官方镜像出现 `libxcb.so.1` 相关导入错误，应避免安装普通 `opencv-python` 覆盖镜像中的 headless 版本；使用国赛中文路径时，数据模块提供基于 `np.fromfile` 与 `cv2.imdecode` 的读取兼容方式。权重缺失、环境差异或耗时超限时不能将未完成评测视为成功提交。

---

## 7. 项目结构

根目录包含 `README.md`、`LICENSE.md`、`.gitattributes`、`.gitignore`；`国赛文件/` 下含 `AI_HANDOFF.md`、`cxr_finals/`（`code/model.py`、`code/predict_and_cost.py`、`code/train/`、`code/utils/`、`model/`、`evidence/`、`licenses/`、模型核验材料与数据申明清单）、`cxr_national/`（轻量模型及训练记录）和 `国赛要求/`；根目录 `国赛要求/` 也保存官方赛事说明及提交模板；`省赛文件/` 下含 `submission/`、`report.md`、`说明文档/`、`项目文档/` 及比赛规则。原始数据 `cxr_first/`、`人工智能_决赛/` 存放在本地，不随仓库分发。

---

## 8. 模块与类关系

### 8.1 predict_and_cost.py

加载模型及配置，读取元数据和图片，完成预热、随机 Study 计时及全量推理，按官方接口写出预测和耗时文件。

### 8.2 train/train.py 与 train/engine.py

组织 official 独立验证和 patient_kfold 患者折训练模式，管理参数、数据加载、训练过程、模型选取及训练输出。

### 8.3 utils/data.py 与 utils/metrics.py

负责 CSV 数据读取、Study 分组、患者折划分、图像预处理及多标签指标计算，为训练与验证提供统一的数据和评价口径。

### 8.4 model.py 与 train/evaluate_oof.py

模型模块实现多种视觉骨干、分类头及 Study 集成结构；评估模块支持折外或验证集评估、融合权重搜索、温度校准和部署权重导出。

---

## 9. 主要算法与实现思路

### 9.1 程序主流程

读取官方图像与 CSV → 按 Study 组织图像及标签 → 图像预处理 → 多骨干训练与独立验证或患者折评估 → 模型选择、温度校准与融合 → 部署权重导出 → 按 Study 推理及计时 → 输出官方格式 CSV 与 JSON。

### 9.2 多成员与多视图融合

将同一 Study 的图像送入对应输入尺寸的网络，对视图预测进行聚合后融合不同成员的概率。当前候选配置同时提供逐类别成员权重、温度参数、视图权重和最大值混合参数，以减少对单一模型与单一视图的依赖；其效果不能代替正式官网评测。

### 9.3 长尾多标签学习与患者级验证

训练代码支持 ASL、加权 BCE、Focal、Two-Way 及排序相关损失，通过 SAM、EMA 等训练策略探索泛化性能；对于患者级交叉验证，按患者划分训练与验证折，减少同一患者信息跨折泄露。只应在符合竞赛规则的数据划分下使用这些方法。

### 9.4 合法性与边界检查

外部数据不得用于国赛训练或调参；仅采用满足竞赛规则且来源可核验的上游预训练权重。预测必须限制在单个 Study 内，测试集不得参与优化。评测包还需满足官方文件大小、耗时和核验材料要求；未通过耗时测试或权重大小核验的提交不产生有效分数。

---

## 10. 当前版本说明

### v3.1.1

v3.1.1（2026-12-09，本次文档整理）为比赛结束后的最终成果归档，原仓库记载省赛77.95分、二等奖，国赛61.80分、全国三等奖；正式国赛获奖提交包已发布到 Releases，保留未成功提交的后续候选及历史实验。本文档依据仓库静态证据整理，未重新执行训练、推理或线上评测。

### 新旧版本实现对比

省赛侧重 Macro-AUC 与 Macro-F1，使用预测 CSV 与独立计时脚本；国赛新增数据并引入 Macro-PR-AUC 及加权 F1，统一 `predict_and_cost.py` 完成计时与预测，并发展出异构六成员融合、逐类权重和患者级验证方案。

### 版本历史

v3.1.1（2026-12-09 文档整理）：比赛结束最终归档；v2.6.4（2026-12-07，配置创建日期）：六成员融合候选，超时未成功提交；v2.6.3：全量28,072个带标签 Study 的五折交叉验证实验；v2.6.2：本地 FINALS_700 记录64.11%；v2.3.1：线上61.80分历史基准（正式提交包于2026-12-09发布至 Release）；v2.2.1：线上61.18分；v2.1.1：线上59.06分；v1.25.1：省赛77.95分，二等奖；v1.24.1：省赛77.93分提交材料归档。未标日期的历史版本仅记录原仓库提供的版本与结果，不补造日期。

---

## 11. 已知限制

本项目仅面向指定竞赛的胸片多标签分类任务，不构成医疗诊断或临床有效性的证明。原始图像不在 Git 仓库中，省赛最终权重须从对应 Release 获取；国赛当前配置是 v2.6.4，根目录原说明将其与61.80分历史底座混合描述，不能直接把当前文件等同于获奖模型。国赛获奖版本的独立 Release 资产 `v2.3.1_61.80_submission.zip` 已核实公开上传完成；截至本次文档整理，未查到 v2.6.4 候选的独立公开 Release 资产，因此不提供未经核实的下载链接。Release 大文件未在本次文档整理中重新下载、解压或运行，实际推理性能依赖权重、数据和硬件环境。

---

## 12. 第三方组件与许可证

项目依赖 PyTorch、torchvision、OpenCV、NumPy、pandas、Pillow、scikit-learn 等组件，分别遵循各自原始许可证。国赛 `cxr_finals/evidence/upstream_pretrain_statement.md` 记录 EfficientNetV2 与 ConvNeXt 预训练权重来源，`cxr_finals/licenses/torchvision_BSD-3-Clause.txt` 保存上游许可；MobileNetV3-Small 的上游说明和 BSD-3-Clause 文本见 `cxr_national/evidence/` 与 `cxr_national/licenses/`。第三方模型、赛事资料、数据及其他非团队原创材料不因仓库根许可证而获得额外授权。

本项目自身的授权方式见：[`LICENSE.md`](./LICENSE.md)

---

## 13. 版权与使用声明

- 本项目仅可在仓库根目录 [`LICENSE.md`](./LICENSE.md) 允许的范围内使用、复制、修改、发布或传播。
- 不得删除、隐瞒或篡改项目来源及版权信息，不得将本项目直接冒充为自己的原创作品、课程作业、比赛作品或商业成果。
- 对本项目进行修改、二次发布、商业使用或其他形式再利用时，应遵守 `LICENSE.md` 中的授权要求；需要另行授权的，应事先取得许可。
- 本项目按现状提供，不保证绝对正确、完整、无缺陷或适用于特定用途。因运行、使用、修改、提交或二次开发产生的风险与后果，由使用者自行承担。
- 项目包含的第三方代码、工具、资源或组件，仍分别遵循其原始许可证和版权声明。

以上仅为 README 中的通用提示。具体版权归属、授权范围、使用限制、免责声明及其他约定，均以仓库根目录中的 [`LICENSE.md`](./LICENSE.md) 为准。

---

## 14. 隐私说明

程序读取本地竞赛图像和元数据，输出预测 CSV、训练日志、权重与指标。原始数据集不随仓库公开；发布前需核查患者或检查标识、本地绝对路径、日志、核验材料及赛事分发限制，不应公开未获授权的医学图像、个人信息或受限测试数据。

---

## 15. 联系方式

如需交流项目实现思路或反馈问题，可通过以下邮箱联系：

```text
15723209543@163.com
```

---

## 16. 结语

**本仓库记录的是团队参加2026年第八届全国高校计算机能力挑战赛人工智能赛道胸片题的完整竞赛历程与成果。** 从省赛二等奖（77.95分）到国赛三等奖（61.80分），团队围绕胸片多标签分类持续开展数据处理、模型训练、融合优化、耗时测试及比赛提交。

感谢队友**步凡、洪皓**作为仓库代码共同提交者，参与赛题研究、代码开发和团队协作；感谢**合肥工业大学宣城校区电子实验室李春华老师**举办比赛，并对我们完成本次赛题与推进项目给予支持。

希望本项目能为医学图像多标签分类的后续学习、研究及合规竞赛实践提供参考。

---
