# submission3：三模型独立训练与两票预测

运行环境沿用 `deepStudy`，数据集仍放在项目根目录的 `cxr_first/`。`submission` 和 `submission2` 均不参与本版本训练。比赛只允许使用官方训练数据，因此三个网络均以 `weights=None` 初始化，不下载 ImageNet 或其他外部预训练参数。

## 模型与论文

CVPR 和 ICML 均列于 [中国计算机学会人工智能方向 A 类会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)。这里使用论文的网络结构，并把最终分类层改成 10 个独立 logits；这不等于复现论文原有数据集、权重或成绩。

| 模型 | 主会论文 | 本题选用原因 |
| --- | --- | --- |
| ResNet‑18 | [Deep Residual Learning for Image Recognition，CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) | 残差连接，已有胸片项目结构基础，参数量适中 |
| DenseNet 轻量配置 | [Densely Connected Convolutional Networks，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.pdf) | 保留密集特征复用，把密集块层数设为 `(4,8,12,8)`、增长率设为 16，以降低纯 CPU 训练耗时 |
| EfficientNet‑B0 | [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks，ICML 2019](https://proceedings.mlr.press/v97/tan19a.html) | 小型高效网络，在有限资源下提供第三种结构 |

三个模型的参数互不共享，分别使用 Adam 优化器。每一轮按表中的顺序，各训练一轮、验证一轮；各自只跟自己的历史最佳 Study 级 Macro‑AUC 比较。连续 5 轮未改善的模型单独提前停止。`train.py` 不写测试答案。

当前先完整训练 3 轮作为初始实验，批量大小 64；训练前先用官方验证集分别测量三模型的随机初始化基线。不会抽样或删减训练图片。后续若要延长训练，在 `code/train.py` 中调高 `EPOCHS`，然后从已保存的统一 pth 继续。

## 文件

| 路径 | 作用 |
| --- | --- |
| `code/model.py` | 数据集接口与三种网络的十标签分类头 |
| `code/train.py` | 按轮交替训练、独立比较 AUC、记录日志、保存统一 checkpoint |
| `code/predict.py` | 分别读取三个最佳模型，独立预测，按两票规则生成 CSV |
| `code/utils.py` | 官方 CSV 和图片读取、Study 聚合、指标与文件写出 |
| `code/requirements.txt` | 赛项规定和代码使用的依赖 |
| `code/test_submission3.py` | 快速检查三模型接口、训练顺序、两票规则和 CSV 格式 |
| `model/best_model.pth` | 一个文件保存三组独立的最佳参数及训练进度；训练时生成 |
| `results/submission.csv` | 只在运行预测脚本后生成的正式提交文件 |

## 运行

在项目根目录激活 `deepStudy` 后执行：

```powershell
python submission3/code/test_submission3.py
python submission3/code/train.py
python submission3/code/predict.py
```

训练记录保存在项目根目录 `说明文档/训练记录/`，终端每 20 秒至少打印一次当前真实进度。若训练中断，再运行 `train.py` 会从统一 pth 中三个模型各自的上一轮参数继续，优化器会重新初始化。模型文件须含三组完整最佳参数，`predict.py` 才能运行。
当三个模型尚未各完成至少一轮训练时，`predict.py` 会拒绝把随机初始化基线生成提交文件。
日志里的 `acc`、`val_acc` 是十个标签逐位判断的准确率。训练 `loss` 带正类权重，`val_loss` 是普通 BCE，两者不可直接比较；模型是否更新仅看同一模型自身的验证集 Study 级 Macro-AUC，不用训练准确率作决定。

## 两票判定和提交 CSV

对同一 `Study_id`、同一类别，三个模型分别产生概率。取三个概率的中位数作为提交的 `Probability`：它大于 0.5 当且仅当至少两个模型的该类别概率大于 0.5。没有平均特征、logits 或模型参数。每个 Study 仍固定输出类别 1–10 共十行，包括低于 0.5 的类别；表头保持：

```csv
Subject_id,Study_id,Predict_class,Probability
```

主办方只接收最终 CSV 时，仅提交 `results/submission.csv`。当前 `deepStudy` 是 CPU 版 PyTorch；训练三种网络会比训练单个模型耗时更久。完整训练完成前不要把随机初始化阶段的结果当作有效提交答案。
