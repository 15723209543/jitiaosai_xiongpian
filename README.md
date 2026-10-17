# 2026 全国高校计算机能力挑战赛——人工智能赛道：胸部 X 光多标签分类

面向 2026 年第八届全国高校计算机能力挑战赛人工智能赛道胸部 X 光多标签分类题的本地训练与提交工程。

项目以课堂 CNN 案例 `day07/01_CNN案例_图像分类.py` 为主要代码模板，针对本届比赛的 `cxr_first` 数据结构、多标签任务和 `Study_id` 级提交规则进行适配。当前工程完成了数据读取、CNN 训练、验证集评估、最佳模型保存、测试集预测和 `submission.csv` 生成。

> **用途说明：** 本项目用于竞赛学习与算法实践，不用于临床诊断。胸部 X 光数据及相关结果应严格按照赛事规定使用，不得擅自传播。

## 1. 项目当前状态

- 已适配官方 `train.csv`、`valid.csv`、`test.csv` 数据格式。
- 训练集：`18,513` 个 Study，对应 `30,344` 张图片。
- 验证集：`859` 个 Study，对应 `1,422` 张图片。
- 测试集：`1,414` 个 Study，对应 `2,218` 张图片。
- 模型输出 10 个类别，采用多标签 sigmoid 概率。
- 验证和最终提交均按 `(Subject_id, Study_id)` 对同一检查的多张图片概率逐类别取平均。
- 训练使用 `BCEWithLogitsLoss + Adam`。
- 最佳模型按验证集 `Macro-AUC` 严格提高保存；`Macro-F1` 作为辅助观察指标。
- `train.py` 只负责训练和验证，不生成提交 CSV。
- `predict.py` 是正式生成 `submission.csv` 的唯一入口。
- 当前压缩包中的 `config.json` 记录：最佳轮次 `1`，验证 `Macro-AUC=0.6614479`，`Macro-F1=0.0920341`。该结果来自当前仅完成 1 轮的联调训练，不代表正式比赛成绩。

## 2. 比赛任务

本题是**十类多标签胸部 X 光分类**。

与普通单标签分类不同，一张胸片可能同时存在多个病变，因此模型不能使用 `argmax` 选择唯一类别，而是对十个类别分别输出概率。

官方类别顺序固定为：

| ID | 类别 |
|---:|---|
| 1 | Enlarged Cardiomediastinum |
| 2 | Pneumothorax |
| 3 | Consolidation |
| 4 | Pneumonia |
| 5 | Edema |
| 6 | Cardiomegaly |
| 7 | Atelectasis |
| 8 | Lung Opacity |
| 9 | Pleural Effusion |
| 10 | No Finding |

其中 `No Finding` 为无异常发现类别，数据接口会检查它不能与其他病变类别同时出现。

## 3. 数据结构

本地数据目录应放在项目根目录：

```text
项目根目录/
├─ cxr_first/
│  ├─ train.csv
│  ├─ valid.csv
│  ├─ test.csv
│  ├─ train/
│  │  └─ <Subject_id>/<Study_id>/<Dicom_id>.jpg
│  ├─ valid/
│  │  └─ <Subject_id>/<Study_id>/<Dicom_id>.jpg
│  └─ test/
│     └─ <Subject_id>/<Study_id>/<Dicom_id>.jpg
│
├─ submission/
│  ├─ code/
│  │  ├─ model.py
│  │  ├─ train.py
│  │  ├─ predict.py
│  │  ├─ utils.py
│  │  └─ requirements.txt
│  ├─ model/
│  │  ├─ best_model.pth
│  │  └─ config.json
│  └─ results/
│     └─ submission.csv
│
├─ 说明文档/
│  ├─ 训练记录/
│  └─ 相关文档/
│
└─ README.md
```

`cxr_first` 是主办方数据，**不应提交到 GitHub**。`.idea`、缓存、临时测试文件同样不属于提交内容。

训练/验证 CSV 的核心字段为：

```text
Dicom_id,Subject_id,Study_id,ViewPosition,PatientOrientation,Rows,Columns,Predict_class
```

测试集没有 `Predict_class`，因此不能从测试集计算真实准确率或 F1。

## 4. 代码职责

| 文件 | 职责 |
|---|---|
| `submission/code/model.py` | 数据集封装与 CNN 模型；直接运行只打印模型结构和参数量 |
| `submission/code/train.py` | 训练、验证、Macro-AUC/Macro-F1 计算调用、最佳模型保存、训练日志 |
| `submission/code/predict.py` | 验证函数与测试集预测；直接运行后生成正式 CSV |
| `submission/code/utils.py` | 图片读取、CSV 检查、标签解析、Study 聚合、AUC/F1、CSV 写出、训练日志和进度 |
| `submission/code/requirements.txt` | 复现环境依赖 |
| `submission/model/best_model.pth` | 当前保存的最佳模型权重 |
| `submission/model/config.json` | 最佳模型对应的类别、尺寸、阈值、Study 聚合方式及验证指标 |
| `submission/results/submission.csv` | 运行 `predict.py` 后生成的提交文件 |

整个工程的核心源码只放在 `submission/code` 的四个 Python 文件中。

## 5. 模型结构

当前 CNN 输入统一缩放为 `160×160` RGB 图片：

```text
RGB 160×160
  ↓
Conv2d(3,16,3) → ReLU → MaxPool
  ↓
Conv2d(16,32,3) → ReLU → MaxPool
  ↓
Conv2d(32,64,3) → ReLU → MaxPool
  ↓
AdaptiveAvgPool(6×6)
  ↓
Flatten
  ↓
Linear(2304,1024) → ReLU → Dropout(0.5)
  ↓
Linear(1024,512) → ReLU → Dropout(0.5)
  ↓
Linear(512,128) → ReLU
  ↓
Linear(128,10)
```

模型共有 `2,975,658` 个参数。

这里的最后一层输出是 10 个 logits，不直接使用 Softmax。因为本题是多标签任务，训练时使用：

```text
BCEWithLogitsLoss
```

预测时再对十个 logits 分别使用 sigmoid：

```text
probability = sigmoid(logit)
```

因此一张图片可以同时得到多个大于 `0.5` 的类别概率。

## 6. 数据处理与 Study 聚合

### 6.1 图片预处理

程序对图片执行：

1. 检查文件是否存在、是否为空；
2. JPEG 在解码阶段尽可能先进行降采样；
3. 转换为 RGB；
4. Resize 到 `160×160`；
5. `ToTensor()`；
6. 使用均值 `0.5`、标准差 `0.5` 做三通道标准化。

当前没有使用外部标注数据或外部预训练权重。

### 6.2 多标签解析

例如：

```text
7;6;8
```

表示第 6、7、8 类同时为阳性。

程序会将其转换成长度为 10 的多热向量：

```text
[0,0,0,0,0,1,1,1,0,0]
```

同时检查：

- 类别是否在 `1-10`；
- 是否有重复类别；
- `No Finding` 是否与其他类别同时出现；
- 同一 `Study_id` 的标签是否一致；
- 同一 `Study_id` 是否错误地对应多个患者。

### 6.3 为什么按 Study 聚合

官方评分和提交对象是 `Study_id`，而一个 Study 可能包含多张胸片。

因此验证和测试预测不是简单地把每张图片当成最终结果，而是：

```text
一张图片
   ↓
CNN
   ↓
10维 sigmoid 概率
   ↓
同一 Subject_id + Study_id 的多张图片
   ↓
逐类别算术平均
   ↓
得到一个 Study 的 10维概率
```

这样可以保留同一检查的多个投照视角，再按照比赛的检查级对象计算指标和生成 CSV。

## 7. 训练方式

直接运行：

```powershell
python .\submission\code\train.py
```

也可以使用指定解释器：

```powershell
& "C:\Users\LENOVO\.conda\envs\jitiaosai\python.exe" .\submission\code\train.py
```

当前训练参数：

| 参数 | 当前值 |
|---|---:|
| Batch Size | 16 |
| Image Size | 160 |
| Num Workers | 2 |
| Epochs | 1 |
| Learning Rate | 1e-4 |
| Dropout | 0.5 |
| Threshold | 0.5 |
| Loss | BCEWithLogitsLoss |
| Optimizer | Adam |

`EPOCHS=1` 是当前压缩包中的快速联调设置，不代表最终建议训练轮数。正式训练应根据固定验证集的 Macro-AUC/Macro-F1 和实际训练时间重新确定。

训练完成后会保存：

```text
submission/model/best_model.pth
submission/model/config.json
```

并在：

```text
说明文档/训练记录/
```

保存终端训练日志。

### 最佳模型如何选择

当前规则为：

```text
验证 Macro-AUC 严格提高
        ↓
保存 best_model.pth
        ↓
同步更新 config.json
```

如果 Macro-AUC 没有提高，则不覆盖已有最佳模型。

`Macro-F1` 用于辅助判断，但当前代码**不以 Macro-F1 作为最佳模型保存条件**。

## 8. 预测与提交

训练完成并确认最佳模型后运行：

```powershell
python .\submission\code\predict.py
```

程序读取：

```text
cxr_first/test.csv
cxr_first/test/
submission/model/best_model.pth
submission/model/config.json
```

然后：

1. 按 `test.csv` 顺序读取测试图片；
2. CNN 输出 10 个 logits；
3. sigmoid 得到 10 个类别概率；
4. 按 Study 对多张图片概率逐类别平均；
5. 使用 `0.5` 作为默认阈值；
6. 输出所有概率 `>=0.5` 的类别；
7. 如果十个类别全部低于 `0.5`，保留概率最高的一个类别；
8. 按患者、检查、类别稳定排序；
9. 写出 UTF-8 编码的 `submission.csv`。

最终文件：

```text
submission/results/submission.csv
```

表头必须为：

```csv
Subject_id,Study_id,Predict_class,Probability
```

其中：

- `Subject_id`：患者 ID；
- `Study_id`：检查 ID；
- `Predict_class`：1-10 的类别编号；
- `Probability`：对应类别概率，保留 8 位小数。

### 关于“全部低于 0.5”

官方规程明确了默认 `0.5` 阈值，但没有进一步规定“十个类别全部低于 0.5”时的 CSV 表示方式。

当前工程采用：

> 全部低于 0.5 时，输出该 Study 概率最高的类别。

这是本项目为保证每个 Study 至少有一条结果而采用的实现策略，不应理解为官方额外规定。若后续官方发布 sample submission 或新的校验规则，应以最新官方要求为准。

## 9. 指标概览

本项目真正用于比赛模型选择的核心指标是：

### Macro-AUC

先分别计算 10 个类别的 ROC-AUC，再求平均：

```text
Macro-AUC
= (AUC1 + AUC2 + ... + AUC10) / 有效类别数量
```

如果某一类别在验证集中没有同时出现正样本和负样本，则该类别无法计算 ROC-AUC，程序会将其排除，并在终端明确提示。

Macro-AUC 越高，说明模型整体上越能把真正的阳性检查排在阴性检查前面。

### Macro-F1

先分别计算十个类别的 F1，再取平均：

```text
F1 = 2 × Precision × Recall / (Precision + Recall)

Macro-F1
= (F1_1 + F1_2 + ... + F1_10) / 10
```

它基于 `0.5` 阈值后的离散预测，反映模型在各类别上的精确率和召回率平衡。

比赛排名规则是：

```text
第一比较：Macro-AUC
      ↓
只有 Macro-AUC 相等
      ↓
第二比较：Macro-F1
```

因此，不能把 `Macro-F1=0.09` 理解成“只有 9% 的图片预测正确”，也不能把 `Macro-AUC=0.66` 理解成“准确率 66%”。

完整的终端字段解释见：

`说明文档/相关文档/终端输出与评价指标说明.md`

## 10. 训练日志

每次运行 `train.py` 会在：

```text
说明文档/训练记录/
```

创建：

```text
训练记录_YYYYMMDD_HHMMSS_ffffff.log
```

日志与终端同步写入，主要包含：

- 当前设备；
- 训练/验证图片数量；
- batch size；
- epoch；
- learning rate；
- 每阶段真实进度；
- train loss；
- train acc；
- validation loss；
- validation acc；
- Macro-AUC；
- Macro-F1；
- 最佳轮次；
- 模型保存位置。

需要注意：

```text
进度: 640/30344
```

表示已经处理了 `640` 张图片。

而：

```text
batch: 40/1897
```

才表示当前已经处理 `40` 个 batch。

两者不是同一个单位。

## 11. 环境

官方规程环境：

```text
Python 3.12
PyTorch 2.10.0
torchvision 0.25.0
GPU: NVIDIA T4 16GB
CPU: 8核
内存: 32GB
CUDA: 12.8
```

项目依赖：

```text
torch==2.10.0
torchvision==0.25.0
numpy>=1.26,<3
pandas>=2.2,<4
Pillow>=10,<13
```

安装：

```powershell
conda activate jitiaosai
pip install -r .\submission\code\requirements.txt
```

当前压缩包的历史联调是在 `deepStudy` CPU 环境中完成的，实际版本为：

```text
Python 3.12.13
torch 2.13.0+cpu
torchvision 0.28.0+cpu
```

因此该联调结果只能用于验证代码流程，不能作为官方 T4 环境性能结论。

## 12. 性能与限制

当前模型参数量：

```text
2,975,658
```

当前 `best_model.pth` 文件大小约：

```text
11.35 MiB
```

明显低于官方 `500 MB` 模型大小限制。

此前在本机 CPU 上进行的真实 JPG 读取、预处理和单张前向诊断平均约 `74.16 ms`，但这不是官方合规结论。正式比赛要求的单张图像端到端延迟应在官方指定的 T4 环境中重新测量。

当前工程没有使用：

- 外部标注数据；
- 外部预训练模型；
- K 折训练；
- 模型融合；
- TTA；
- 第二套模型。

这些内容如后续实验需要增加，应单独记录版本和验证结果，不应与当前基线混在一起。

## 13. 提交前检查

运行预测后，建议至少检查：

```text
[ ] best_model.pth 与 config.json 来自同一次最终训练
[ ] submission.csv 文件名正确
[ ] CSV 为 UTF-8 编码
[ ] 表头为 Subject_id,Study_id,Predict_class,Probability
[ ] Subject_id / Study_id 未发生丢失或错位
[ ] Predict_class 全部在 1-10
[ ] Probability 全部位于 [0,1]
[ ] 没有重复 Study + Predict_class
[ ] 覆盖全部 1414 个测试 Study
[ ] 没有把 cxr_first 上传到 GitHub
[ ] 正式提交前重新确认官方最新公告
```

初赛按规程提交预测 CSV；复赛还需按要求保留模型。

## 14. 文档

- `说明文档/相关文档/提交代码使用说明.md`：代码文件和运行方式。
- `说明文档/相关文档/2026提交格式与适配说明.md`：比赛提交字段与 Study 级适配。
- `说明文档/相关文档/数据接口模板说明.md`：数据字段、标签和 Study 聚合。
- `说明文档/相关文档/后续调整与规划.md`：后续实验顺序。
- `说明文档/相关文档/解释器与依赖检查报告.md`：环境和依赖检查。
- `说明文档/训练记录/README.md`：训练日志保存方式。
- `说明文档/相关文档/终端输出与评价指标说明.md`：终端字段和指标详细解释。
- `说明文档/相关文档/胸部X光多标签分类项目完整说明.pdf`：项目完整说明。
- `说明文档/相关文档/胸部X光多标签分类技术报告_暂定版.pdf`：技术报告。

## 15. 版本与仓库约定

本项目以 Git 版本管理代码、模型配置和说明文档。

提交信息采用：

```text
版本号 类型(影响范围): 行为
```

例如：

```text
v1.0.2 feat(train): 优化本地训练流程
```

版本号和正式比赛提交次数应由实际比赛记录维护，不在 README 中虚构。

原始数据、`.idea`、缓存和临时测试文件不提交。模型和提交结果是否公开，应根据赛事数据使用规定谨慎处理。

## 16. 说明

本项目中的比赛规则以压缩包内《【赛项规程】2026年第八届全国高校计算机能力挑战赛.pdf》及后续官方公告为准。

代码中的 CNN 结构来源于课堂案例，数据读取、Study 聚合、比赛指标、提交 CSV 和相关校验为本项目针对比赛要求所做的适配。

项目用于学习和竞赛实践，不构成医疗诊断工具，也不应据此对真实患者作出医疗判断。
