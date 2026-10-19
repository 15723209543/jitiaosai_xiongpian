# submission4：五模型独立训练与三票预测设计

> 归档说明：这是开发阶段的设计文档，故保留原 `submission4` 及旧版目录名称。2026-10-19 起，实际运行目录已更名为 `submission/`；原 `submission/`、`submission2/`、`submission3/` 已打包至本地 `三个不用的模型.zip` 并上传到仓库 Release。以下原始设计文字作为历史记录保留。

日期：2026-10-19。状态：设计待复核；不代表已经训练或获得比赛成绩。

## 目标与边界

在既有 `submission3` 流程上，新建且只修改 `submission4/` 的程序文件；`submission/`、`submission2/`、`submission3/` 均保持原样。训练使用项目根目录的 `cxr_first/train.csv`、`cxr_first/valid.csv` 和对应图像；`train.py` 只训练、验证、保存一个 `model/best_model.pth`，不生成测试答案。`predict.py` 只读取训练好的统一 PTH，预测 `cxr_first/test.csv`，写 `results/submission.csv`。用户自行运行训练，本次代码交付不启动正式训练。

先将工作分支快进到已核对的远端 `main`，之后仅以普通提交增加新文件，不强推、不覆盖历史版本。项目根目录已有的训练权重和记录原样保留。

## 五个相互独立的模型

固定训练与保存顺序如下，各有自己的网络实例、优化器、历史最佳 AUROC 和最近一轮参数：

1. `cnn_v2`：复用 `submission/code/model.py` 中用户最后可用的四层卷积 CNN 结构和参数名称。
2. `resnet18`：复用 `submission3` 的 ResNet-18 结构。
3. `densenet_lite`：复用 `submission3` 增长率 16、四组 `(4, 8, 12, 8)` 的轻量 DenseNet。
4. `efficientnet_b0`：复用 `submission3` 的 EfficientNet-B0。
5. `regnet_y_400mf`：新增 Torchvision RegNetY-400MF，分类头改为十个独立 logits。

模型均通过 `BCEWithLogitsLoss` 学习十维多标签向量；不使用 softmax，也不把一张图强行归入单一类别。只使用比赛数据，不下载外部预训练权重。图像预处理和 Study 聚合口径沿用 `submission3`，保留一个 Study 多图的情况。

首次启动时，CNN 尝试加载本项目已有 `submission/model/best_model.pth` 的匹配权重；三个旧论文模型尝试加载本地 `submission3/model/best_model.pth` 各自最佳权重；新 RegNet 从随机权重开始。每个来源都要检查模型名称、张量形状和图像尺寸并在终端明确打印。若旧权重不存在，则明确提示该模型从零初始化，仍能运行，不默默将旧模型当作已加载。`submission4` 一旦生成自己的 PTH，以它为续训唯一来源。旧版配置中的校准阈值不移入新三票规则；投票统一按当前概率是否严格大于 0.5。默认保持现有 160×160 输入、批量 64、3 轮初始实验、2 个读取进程和 Adam 学习率 `2e-4`；不通过减少图片数量提速。

## 基线、逐模型更新和组合更新

在任何训练批次之前，五款模型分别对**完整官方验证集**预测一次，记录每款模型的 Study 级 Macro-AUROC、Macro-F1 和准确率；再按下述三票概率计算组合的基线 Macro-AUROC。终端打印基线、设备、是否有 CUDA；无 GPU 时警告训练将较慢并建议使用 GPU。训练进度沿用定时输出，最长约 20 秒出现一次进度信息。

每轮按固定顺序让五款模型各训练一轮、各验证一次，不抽减训练图像。每款验证后将本轮 Study 级 Macro-AUROC 与**它自己的**历史最佳比较；仅当有限且严格升高时更新 `personal_best_state`。每次打印本轮、历史最佳、是否更新、loss、accuracy、AUC、F1 和用时。模型连续五轮不改善，可单独跳过后续训练，但仍参与该轮完整验证和五票计算。

五款模型这一轮各自验证后，用缓存的、同一批完整验证 Study 的五组概率计算组合 Macro-AUROC，不重复跑五次完整推理。第一轮完整训练后的五模型参数先作为首个**可提交组合**，同时打印它与训练前基线的差值，即使它低于随机初始化基线也不能用未训练的 RegNet 代替。自第二轮起，仅当本轮组合 AUROC **严格高于已训练组合历史最佳**时，才把**此轮五款模型的当前参数作为一组**更新到 `ensemble_best_states`。个人最佳与组合最佳是两个互不覆盖的轨道，不能因组合改善抹掉个人历史最佳，亦不能拼接五个不同时期的个人最佳冒充本轮组合最佳。打印本轮组合 AUC、此前最佳 AUC 和整组更新决定。全部模型满足提前停止条件时结束。

一个 PTH 中保存固定模型顺序、图像尺寸、五款模型的最近参数与个人最佳参数、各自指标和轮次、组合最佳的五套参数与指标、完整轮次/中断恢复所需状态。每款模型验证后原子保存一次，并记录当前轮已完成到哪个模型；恢复时不重复或跳过模型。为控制文件大小不保存 Adam 动量状态，续训时重新建立优化器并明确打印。预测只读 `ensemble_best_states`；在五款模型尚未各完成至少一轮训练，或组合最佳仍只来自第零轮随机基线时，拒绝输出正式 CSV。训练日志写入现有 `说明文档/训练记录/`。

## 三票与提交格式

每个模型先独立对图像预测并以 Study 为单位聚合；对同一 Study、同一类别得到五个 `[0,1]` 概率。取其**中位数**作为最终 `Probability`：中位数严格大于 0.5，当且仅当至少三个模型分别预测严格大于 0.5。这不平均网络参数、特征或 logits。组合 AUROC 使用这个连续中位数概率计算，不能先把概率二值化。

输出 UTF-8 `submission4/results/submission.csv`，表头严格为 `Subject_id,Study_id,Predict_class,Probability`；每个 Study 的 `Predict_class` 1–10 各一行，即使概率低于或等于 0.5 也必须保留。若官方测试集为 1414 个 Study，结果应为 14140 条数据行。训练只打印验证结果，不写此文件。

## 结构和验证

`submission4/code/model.py` 只放数据集接口和五款网络定义，`train.py` 只放训练入口与训练循环，`predict.py` 只放验证/预测接口和正式输出入口，其余必要的 CSV、路径、指标、进度工具集中到精简的 `utils.py`。保留 `requirements.txt`、`submission4/README.md`、一个小型自动化测试文件。已有三个版本和其模型、结果文件不改动。

交付前不跑正式训练，只做语法、五个网络的前向形状、旧权重兼容性（有权重时）、小样本流程、个人/组合双轨更新、三票边界、每 Study 十行 CSV 和路径测试。还要估算单 PTH 大小是否低于赛事 500 MB 限制；没有目标 T4 实机基准时，不能声称已满足端到端单图 100 ms，代码和 README 要明确如何实测及超限风险。

参考：比赛官网 https://www.ncccu.org.cn/index/Paper/case1.html ；CCF A 类目录 https://www.ccf.org.cn/Academic_Evaluation/AI/ ；RegNet 论文 https://openaccess.thecvf.com/content_CVPR_2020/html/Radosavovic_Designing_Network_Design_Spaces_CVPR_2020_paper.html 。
