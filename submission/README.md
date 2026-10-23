# submission：2026 胸片题当前代码与核验材料

本目录的代码版本已依据项目根目录《比赛参赛规则_胸片题.pdf》更新。代码、权重来源及核验表可以推送到仓库；**当前还没有完成训练的 `best_dual_model.pth`、`dual_config.json` 与对应的新 `submission.csv`，因此不能直接把本目录压缩后冒充最终材料。** `results/submission.csv`、`model/best_model.pth` 和 `config.json` 是旧单模型历史产物，保留但不混入新的双模型材料。

## 文件职责

| 位置 | 作用 |
|---|---|
| `code/model.py` | 胸片读取、缩放、训练期轻微亮度/对比度增强；ResNet18 与 EfficientNet-B0 十标签网络 |
| `code/train.py` | 用官方 train 训练、独立 valid 验证；校验 ImageNet 权重哈希；按验证 Macro-AUROC 保存双模型最佳参数 |
| `code/predict.py` | 固定权重 `eval` 推理；按 Study 汇总并只从这里生成新的评分 CSV |
| `code/utils.py` | 官方 CSV 读取、多标签解析、Study 聚合、指标、四列表写出和终端进度 |
| `code/settings.py` | 当前实验参数与相对项目根目录的数据/模型路径 |
| `code/requirements.txt` | 官方要求的 Python 包版本 |
| `cost.py` | 复用 `predict.py` 的加载和推理函数；5 张预热、100 张单图、3 轮 batch=1 计时，完整 Study 的 CSV 核对另行进行 |
| `pretrain_model/` | 官方公开的 ImageNet-1K EfficientNet-B0 原始权重、来源及实际 SHA-256 |
| `licenses/` | torchvision BSD-3-Clause 与上游 timm Apache-2.0 许可证全文 |
| `模型核验材料与数据申明清单.xlsx` | 规程附录 A 的 A1–A6 与数据/验证声明；训练后仍须核对模型与耗时 |
| `model/` | 原单模型权重保留；新训练成功后新增 `best_dual_model.pth`、`dual_config.json` |
| `submission.csv` | 新双模型预测后生成；旧 CSV 在 `results/` 不会被覆盖 |

## 训练与预测

从项目根目录运行：

```powershell
python submission/code/train.py
python submission/code/predict.py
python submission/cost.py pictures_100 pictures_5
```

训练使用 `cxr_first/train.csv`、`train/`，验证使用 `cxr_first/valid.csv`、`valid/`，均为官方数据。验证集不并入训练。ResNet18 若检测到结构匹配的旧权重便热启动；EfficientNet-B0 必须读取 `pretrain_model/efficientnet_b0_rwightman-7f5810bc.pth` 并核对 SHA-256，特征层学习率低于新分类头。两个模型独立更新；在训练前先验证，第 1–12 轮分别与自身最佳 AUROC 比较，再以验证集 Study 级融合 AUROC 决定是否保存双模型参数。连续 5 轮融合不提升则早停。训练进度约每 20 秒打印一次，日志保存在 `../说明文档/训练记录/dual_resnet18_efficientnet_b0/`。

推理只用训练后固定的双模型权重、`eval` 和 FP32；不读取测试标签、不估计测试集先验或归一化统计量。`predict.py` 对每张图使用确定性预处理，同一 Study 的多图平均后融合，生成 `submission/submission.csv`。四列依次为 `Subject_id,Study_id,Predict_class,Probability`，每个 Study 恰好十行；0.5 阈值不删除低概率行。当前官方 test 清单为 1414 个 Study，因此预期 14140 条数据行。

当前 `deepStudy` 环境经检查为 CPU 版 PyTorch，双模型完整训练会很慢；ImageNet 权重主要改善初始化与收敛机会，**不会把 CPU 变成 GPU**。建议安装与本机显卡兼容且符合赛事版本要求的 CUDA 环境再正式训练。新模型本地 AUROC、官网成绩与指定硬件耗时均未验证，不作保证。

## 最终材料包

规则附录 A 给出的核验包结构为：

```text
队伍名_最终提交材料.zip
├─ code/                # train.py、predict.py、model.py、utils.py、settings.py、requirements.txt
├─ model/               # 最终实际推理使用的 best_dual_model.pth 与 dual_config.json
├─ pretrain_model/      # 原始公开预训练权重与来源说明
├─ licenses/            # 两份许可证原文
├─ cost.py
├─ 模型核验材料与数据申明清单.xlsx
├─ 模型文件清单.txt      # 最终训练后按实际文件名、字节数、SHA-256 填写
└─ submission.csv       # 必须是所提交权重/代码对应、且经确认的历史最高分 CSV
```

不要把 `cxr_first/`、`.idea/`、测试缓存、旧版 `results/submission.csv`、旧单模型参数或训练中断的临时文件打入**新双模型**材料包。新模型训练结束后应先在官方数据上运行 `predict.py`，再运行 `cost.py`；若完整测试集可用，必须确认独立 Study 核对不一致数为 0。单图计时与多视图 Study 的最终结果不是同一个统计单位，第 7 条的逐一比对方式尚需主办方澄清。最后核验模型必要文件解压后合计不超过 500MB，填写实际文件清单。若新双模型官网分数不高于旧模型，应提交确实获得最高分的旧版本对应材料，不能混搭不同版本。

同目录单元测试可运行 `python -m unittest discover -s submission/code -p "test_*.py" -v`；只使用临时合成图片，不会训练或覆盖正式 CSV。旧单模型实验记录见 [ResNet调参说明.md](ResNet调参说明.md)，当前调整与规则核对见 [新规程适配方案](../说明文档/相关文档/2026新规程适配方案.md)。
