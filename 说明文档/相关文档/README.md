# 胸部 X 光多标签分类竞赛工程

本项目面向 2026 年全国高校计算机能力挑战赛人工智能赛道胸部 X 光多标签分类题。代码以课堂 `day07/01_CNN案例_图像分类.py` 为模板，只针对真实 `cxr_first` 数据结构和本届 CSV 提交规则做必要修改。项目用于竞赛学习，不用于临床诊断。

## 1. 当前状态

- 数据目录已适配：`cxr_first/train.csv`、`valid.csv`、`test.csv`。
- 训练图片从 `cxr_first/train/...` 读取，验证图片从 `cxr_first/valid/...` 读取。
- 测试图片从 `cxr_first/test/<Subject_id>/<Study_id>/<Dicom_id>.jpg` 读取。
- `train.py` 只训练、验证、保存最佳模型和训练记录。
- `predict.py` 是唯一会写 `submission/results/submission.csv` 的文件。
- 已完成一次 `cnn_v2` 正式训练：第 18 轮最佳验证 `Macro-AUC=0.7600544`；原始 0.5 阈值 `Macro-F1=0.3227999`，验证集逐类校准后为 `0.4257506`；第 23 轮触发早停。

## 2. 目录结构

```text
计算机能力挑战赛——人工智能赛道/
├─ cxr_first/                         # 主办方数据；Git 忽略，不上传
│  ├─ train.csv / valid.csv / test.csv
│  ├─ train/                          # train 图片
│  ├─ valid/                          # valid 图片
│  └─ test/                           # test 图片
├─ submission/
│  ├─ code/                           # 唯一源码位置
│  │  ├─ model.py
│  │  ├─ train.py
│  │  ├─ predict.py
│  │  ├─ utils.py
│  │  └─ requirements.txt
│  ├─ model/
│  │  ├─ config.json
│  │  └─ best_model.pth               # 运行 train.py 后生成
│  └─ results/
│     └─ submission.csv               # 运行 predict.py 后生成
└─ 说明文档/
   ├─ 训练记录/                       # 每次训练自动保留日志
   └─ 相关文档/
```

## 3. 教程复用关系

CNN 是唯一代码模板：

```text
D:/04_深度学习神经网络/代码/day07/01_CNN案例_图像分类.py
D:/04_深度学习神经网络/课件/md/03-卷积神经网络/卷积神经网络CNN.md
```

课堂 CNN 示例的基础测试 Acc 为 `0.57`；课件通过增加卷积通道和全连接参数、Dropout、学习率 `1e-4` 将 CIFAR10 示例提高到 `0.93`。这些数字只属于课堂数据，不是胸片成绩。

ANN 仅提供优化思路：基础 ANN 是 3 个 Linear；优化版增加到 5 个 Linear，并采用标准化、Adam、`lr=1e-4`。教程没有给出优化 ANN 的最终准确率，本项目不编造。

当前完成训练的 `cnn_v2` 仍是课堂“卷积 + ReLU + 最大池化 + 全连接”，只做必要加深：

```text
RGB(160x160) -> Conv(3,16) -> BN -> Pool
    -> Conv(16,32) -> BN -> Pool
    -> Conv(32,64) -> BN -> Pool
    -> Conv(64,128) -> BN -> Pool
    -> AdaptiveAvgPool(3,3)
    -> Linear(1152,256) -> Dropout
    -> Linear(256,128) -> Dropout
    -> Linear(128,10)
```

多标签任务必须使用 `BCEWithLogitsLoss` 和逐类别 sigmoid，不能沿用单标签的 CrossEntropyLoss/argmax。

## 4. 环境

规程环境：Python 3.12、PyTorch 2.10.0、torchvision 0.25.0。

```powershell
conda activate deepStudy
pip install -r .\submission\code\requirements.txt
```

当前实际训练使用 `deepStudy`，其版本为 CPU 版 `torch 2.13.0+cpu / torchvision 0.28.0`，没有 CUDA，因此本地训练速度主要受 CPU 和大图解码限制。代码已使用 JPEG 解码阶段降采样、两个读图进程和轻量 CNN；正式环境仍应按规程版本复核。

## 5. 训练

确认数据复制完整后，直接运行：

```powershell
python .\submission\code\train.py
```

训练流程：

1. 按官方 `train.csv` 和 `valid.csv` 读取，不再随机划分；
2. 每张图训练十维多标签，并用平方根类别权重减轻少数类被忽略的问题；
3. 每轮验证时按 `(Subject_id, Study_id)` 平均同一检查的多张图概率；
4. 输出 epoch、已处理图片数、当前 batch、loss、标签准确率、Macro-AUC、Macro-F1、耗时；
5. 训练前验证磁盘中的现有模型；只有 AUC 更高，或 AUC 相同且 F1 更高时才覆盖；
6. 最多训练 30 轮，当前训练连续 5 轮无改善时提前结束；
7. 同步更新 `config.json`，并把全部终端训练信息保存在 `说明文档/训练记录`。

正常长阶段每 20 秒输出一次真实进度，因此不会长期看不到反馈。`train.py` 不读取测试标签、不预测测试集、不生成 CSV。

## 6. 预测和提交

训练完成后直接运行：

```powershell
python .\submission\code\predict.py
```

脚本加载最佳模型，严格按 `test.csv` 读取 2218 张测试图，汇总为 1414 个 Study，并生成：

```text
submission/results/submission.csv
```

表头固定为：

```csv
Subject_id,Study_id,Predict_class,Probability
```

每个 Study 固定输出类别 1—10 的全部十个概率。预测时用验证集十类分界点做单调概率校准，把分界点映射到默认阈值 `0.5`；它不改变类别内排序和 AUC，也不用于删除提交行。1414 个 Study 应得到 14140 条数据行。

## 7. 代码文件职责

| 文件 | 唯一职责 |
|---|---|
| `model.py` | todo1 数据集、todo2 CNN；main 只打印模型和参数量 |
| `train.py` | todo3 训练、每轮验证、最佳权重/config、训练记录 |
| `predict.py` | todo4 验证函数和正式测试预测；main 唯一写提交 CSV |
| `utils.py` | CSV/图片读取、标签解析、进度、Study 聚合、指标和 CSV 写出 |
| `requirements.txt` | 代码直接依赖及规程固定版本 |

每个函数开头均注明教程复用位置或“本项目自行编写”，实质修改处按课堂注释习惯说明原因。

## 8. 提交前检查

- 不上传 `cxr_first` 和 `.idea`；
- `submission/code` 只保留白名单五个文件；
- 先确认 `best_model.pth`、`config.json` 和 `submission.csv` 都来自同一次最终训练；
- 检查 CSV 编码、四列表头、1414 个 Study 是否全部出现且每个 Study 恰好十行；
- 每日最多提交两次，先在本地完成格式检查；
- 当前 `cnn_v2` 参数量为 427,274，最佳模型约 1.64 MiB；代码仍可兼容历史 `cnn_v1`。`deepStudy` CPU 对一张真实 JPG 的读取、预处理和新结构前向诊断为 30 次平均约 16.98 ms，官网性能最终仍以 T4 实测为准。
