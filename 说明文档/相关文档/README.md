# 胸部 X 光多标签分类竞赛工程

本项目面向 2026 年全国高校计算机能力挑战赛人工智能赛道胸部 X 光多标签分类题。代码以课堂 `day07/01_CNN案例_图像分类.py` 为模板，只针对真实 `cxr_first` 数据结构和本届 CSV 提交规则做必要修改。项目用于竞赛学习，不用于临床诊断。

## 1. 当前状态

- 数据目录已适配：`cxr_first/train.csv`、`valid.csv`、`test.csv`。
- 训练图片从 `cxr_first/train/...` 读取，验证图片从 `cxr_first/valid/...` 读取。
- 测试图片从 `cxr_first/test/<Subject_id>/<Study_id>/<Dicom_id>.jpg` 读取。
- `train.py` 只训练、验证、保存最佳模型和训练记录。
- `predict.py` 是唯一会写 `submission/results/submission.csv` 的文件。
- 已保留两次 CPU 联调训练记录；尚未完成正式训练，也没有伪造模型、成绩或提交结果。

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

当前模型仍是课堂“卷积 + ReLU + 最大池化 + 全连接”：

```text
RGB(160x160) -> Conv(3,16) -> Pool
    -> Conv(16,32) -> Pool
    -> Conv(32,64) -> Pool
    -> AdaptiveAvgPool(6,6)
    -> Linear(2304,1024) -> Dropout
    -> Linear(1024,512) -> Dropout
    -> Linear(512,128)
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
2. 每张图训练十维多标签；
3. 每轮验证时按 `(Subject_id, Study_id)` 平均同一检查的多张图概率；
4. 输出 epoch、已处理图片数、当前 batch、loss、标签准确率、Macro-AUC、Macro-F1、耗时；
5. 仅 Macro-AUC 严格提高时覆盖 `submission/model/best_model.pth`；
6. 同步更新 `config.json`，并把全部终端训练信息保存在 `说明文档/训练记录`。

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

每个 Study 输出所有概率 `>=0.5` 的类别；如果十类都低于 0.5，则输出概率最高的一类，保证每个 Study 至少一行。概率保留 8 位小数，结果按患者、检查、类别稳定排序。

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
- 检查 CSV 编码、四列表头、1414 个 Study 是否全部出现；
- 每日最多提交两次，先在本地完成格式检查；
- 模型参数约 297.6 万，float32 权重约 11.4 MiB；`deepStudy` 本机诊断的单张“读图+预处理+前向”平均为 74.16 ms。官网最终仍以 T4 对训练后模型的实测为准。
