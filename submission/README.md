# submission：五模型独立训练、逐类三票预测

本版只使用官方 `cxr_first/` 数据。三个旧目录已归档到项目根目录的 `三个不用的模型.zip`，仓库的 [GitHub Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-submissions-1-3-20261019) 提供按需下载，不随普通 `git clone` 下载。GitHub 将附件的中文文件名规范化为 `three-unused-models.zip`；从 Release 下载后，请将其改名为 `三个不用的模型.zip` 放在项目根目录。**首次训练**如本地有 ZIP，会从中只读加载旧版课堂 CNN 和三个论文模型的权重；ZIP 不在本机时会明确提示并随机初始化。新增 RegNetY-400MF 始终随机初始化，不下载外部预训练权重。

## 文件与运行

| 路径 | 作用 |
| --- | --- |
| `code/model.py` | 课堂 `cnn_v2`、ResNet-18、轻量 DenseNet、EfficientNet-B0、RegNetY-400MF 及数据集接口 |
| `code/train.py` | 训练前验证基线；每轮依次训练/验证五模型；按个人和整组 AUC 分别更新统一 PTH |
| `code/predict.py` | 读取整组最佳五模型，仅运行此文件才输出测试 CSV |
| `code/utils.py` | 赛题 CSV/图像读取、Study 聚合、指标、三票、日志与进度 |
| `code/test_submission4.py` | 使用四张合成图片运行小型流程检查，不启动真实数据训练 |
| `code/requirements.txt` | 官方推荐运行环境所需的包 |
| `model/best_model.pth` | 训练时生成的统一参数文件；目前尚未生成 |
| `results/submission.csv` | 执行预测后生成的正式提交文件；目前尚未生成 |

在**项目根目录**使用已安装所需库的 Python 3.12 解释器运行：

```powershell
python submission/code/test_submission4.py
python submission/code/train.py
python submission/code/predict.py
```

当前本机 `deepStudy` 为 Python 3.12.13、CPU 版 PyTorch 2.13.0 / torchvision 0.28.0。代码接口已在它上面做小样本验证，但五模型训练请优先在有 CUDA GPU 的环境进行。正式训练和目标 GPU 推理耗时尚未实测，不能承诺满足赛事端到端单图 100 ms 限制。

## 更新与输出规则

初次启动先完整验证五模型各自的 Study 级 AUC，每验证完一个模型就保存一次，全部完成后计算五票基线。默认图像大小 160、批量 64、初始训练 3 轮，不删减图片。每轮每模型验证后，只和自己的历史最佳 Macro-AUROC 比较。五模型完成该轮验证后，用缓存的验证概率计算三票组合 Macro-AUROC；首个完成训练的组合成为可提交组合，以后仅在组合 AUROC 严格提高时整组更新。个人最佳与整组最佳在同一个 PTH 中分开保存。终端和 `说明文档/训练记录/` 会记录每项比较、loss、accuracy、AUC、F1 与进度；慢批次每 20 秒打印当前真实进度。中断后再次运行 `train.py` 可从已保存的基线或轮内模型位置续训，但 Adam 动量重新初始化。需要增加轮数时，调整 `train.py` 的 `EPOCHS`，再运行。

预测时，每个模型分别输出每个类别概率。五个概率取中位数；中位数严格大于 0.5 当且仅当有至少三张阳性票。CSV 按官方要求保留每个 Study 的类别 1–10 共十行，包括概率不超过 0.5 的类别，表头严格为 `Subject_id,Study_id,Predict_class,Probability`。只向比赛网站提交 `results/submission.csv`，不要上传未生成或第零轮基线结果。

按当前五模型规模估算，统一 PTH 保存最近、个人最佳和整组最佳三套参数约 244 MB；实际生成后仍须核查是否低于赛事的 500 MB 限制。代码说明与设计详见 `../说明文档/submission4五模型设计.md`（设计文档保留了原开发阶段的目录名）。
