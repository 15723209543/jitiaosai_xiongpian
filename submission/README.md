# submission：2026 胸片题当前代码与核验材料

本目录按《比赛参赛规则_胸片题.pdf》的核验材料结构组织。当前默认 `submission.csv` 对应 `model/best_dual_model.pth` 与 `dual_config.json`，与下载的 `submission (2).csv` 哈希一致，截图显示官网成绩 **73.51**。历史 69.76 分结果和未评分的三模型输出已移至 `../说明文档/实验归档/`，不能替换默认文件。

## 文件职责

| 位置 | 作用 |
|---|---|
| `code/model.py` | 胸片读取、完整缩放（不裁剪）、训练期轻微亮度/对比度增强；三个十标签网络 |
| `code/train.py` | 双模型从已有最佳参数续训，先验证基线、逐轮比较并保存；不生成 CSV |
| `code/train_single.py` | ConvNeXt-Tiny 从已有最佳参数以更小学习率续训；不生成 CSV |
| `code/predict.py` | 默认双模型预测；只在运行时覆盖评分 CSV |
| `code/predict_joint.py` | 三模型实验推理，输出到 `../说明文档/实验归档/submission_joint.csv`，不覆盖已评分文件 |
| `code/utils.py` | 官方 CSV 读取、多标签解析、Study 聚合、指标、四列表写出和终端进度 |
| `code/settings.py` | 当前实验参数与相对项目根目录的数据/模型路径 |
| `code/requirements.txt` | 官方要求的 Python 包版本 |
| `cost.py` | 复用 `predict.py` 的加载和推理函数；5 张预热、100 张单图、3 轮 batch=1 计时，完整 Study 的 CSV 核对另行进行 |
| `pretrain_model/` | EfficientNet-B0 与 ConvNeXt-Tiny 公开 ImageNet-1K 原始权重、来源和哈希 |
| `licenses/` | 对应的 torchvision、timm 和 ConvNeXt 许可证原文 |
| `模型核验材料与数据申明清单.xlsx` | 规程附录 A 的 A1–A6 与数据/验证声明；训练后仍须核对模型与耗时 |
| `model/` | 原单模型、已完成双模型和 ConvNeXt-Tiny 实验参数；最终材料只取实际用到的模型 |
| `submission.csv` | 官网已确认 73.51 分的双模型结果；训练不会覆盖它 |

## 训练与预测

从项目根目录运行：

训练与预测的数据目录由 `code/settings.py` 根据代码位置确定，数据集 `cxr_first/`（或 `dataset/`）必须与 `submission/` 同级，不向上搜索其他项目。如需显式指定，设置环境变量 `CXR_DATA_ROOT`；相对值始终相对项目根目录，不随 PyCharm 的工作目录变化。

```powershell
python submission/code/train.py
$env:CXR_SINGLE_MODEL = 'convnext_tiny'
python submission/code/train_single.py
python submission/code/predict.py  # 只在需要生成新评分 CSV 时运行
python submission/cost.py pictures_100 pictures_5
```

请在 PyCharm 中运行 `code/train.py` 开始训练；`code/settings.py` 只是配置模块，单独运行不会训练。老师截图中 `parents[:2]` 的报错来自旧版配置代码；当前版本已移除切片，并只查找与 `submission/` 同级的数据集。若仍出现同一行报错，请先更新本地仓库，再确认 PyCharm 打开的确实是更新后的文件。

训练使用官方 `train.csv/train/`，验证只用 `valid.csv/valid/`。现有模型从对应最佳比赛权重续训；初次训练才读取原始 ImageNet 权重并校验哈希。训练前打印 epoch 0 验证结果，之后每轮打印损失与 Study 级 AUROC，只有严格超过之前最佳才更新参数，连续 5 轮不提升早停。训练进度约每 20 秒输出，记录在 `../说明文档/训练记录/`。原始双模型训练至第 9 轮取得验证 AUROC 0.7791；ConvNeXt 至第 4 轮取得 0.7834，之后继续训练均出现回落，故续训调低学习率。**新代码尚未训练，不能宣称达到 0.80。**

推理只用固定权重、`eval` 和 FP32；不读测试标签、不拟合测试集统计量。默认双模型 `submission.csv` 四列依次为 `Subject_id,Study_id,Predict_class,Probability`，1414 个 Study 共 14140 条数据行。按照已评分成功的文件，每个 Study 固定写十类完整概率，0.5 阈值不删行。三模型实验输出单独文件，不会覆盖默认结果。

当前本机环境未发现可用于正式训练的 CUDA；公开 ImageNet 权重不会使 CPU 训练变快。正式续训请使用 GPU、Python 3.12、PyTorch 2.10.0 与 torchvision 0.25.0；新代码的本地 AUROC、官网得分和指定硬件耗时仍须实测。

## 最终材料包

规则附录 A 给出的核验包结构为：

```text
队伍名_最终提交材料.zip
├─ code/                # train.py、predict.py、model.py、utils.py、settings.py、requirements.txt
├─ model/               # 与最终评分 CSV 对应的实际模型参数及配置
├─ pretrain_model/      # 原始公开预训练权重与来源说明
├─ licenses/            # 实际使用的预训练模型许可证原文
├─ cost.py
├─ 模型核验材料与数据申明清单.xlsx
├─ 模型文件清单.txt      # 最终训练后按实际文件名、字节数、SHA-256 填写
└─ submission.csv       # 必须是所提交权重/代码对应、且经确认的历史最高分 CSV
```

不要把 `cxr_first/`、`.idea/`、测试缓存、`../说明文档/实验归档/` 或训练中断文件打入最终材料包。规程附录 A 给出的是目录**示例**；现有 `train.py`、`predict.py`、`cost.py` 均导入 `code/settings.py`，因此正式核验包必须额外保留它。仓库中的 `code/test_*.py`、`code/train_single.py`、`code/predict_joint.py` 用于开发与未评分实验，不放入当前最高分核验包。当前最高分 CSV 对应双模型权重与配置；最终材料只需双模型、EfficientNet 原始预训练权重及对应许可证，**不要把旧单模型和未评分的 ConvNeXt 实验权重混进最高分核验包**。训练得到新成绩后，应重新运行预测和计时，并核对权重、CSV、核验表和 500MB 限额；不得直接宣称训练后新模型仍有 73.51 分。

同目录单元测试可运行 `python -m unittest discover -s submission/code -p "test_*.py" -v`；只使用临时合成图片，不会训练或覆盖正式 CSV。旧单模型实验记录见 [ResNet调参说明.md](../说明文档/相关文档/ResNet调参说明.md)，当前调整与规则核对见 [新规程适配方案](../说明文档/相关文档/2026新规程适配方案.md)。
