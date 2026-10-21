# submission：课堂 CNN 的独立改进版

本目录原为 `submission2`，2026-10-21 起成为当前活动版；原五模型 `submission` 已归档为项目根目录的 `五模型归档.zip`，并存放于[五模型归档 Release](https://github.com/15723209543/jitiaosai_xiongpian/releases/tag/archive-five-model-20261021)。`code/train.py` 只训练、验证和保存最佳参数；`code/predict.py` 才读取测试集并生成 `results/submission.csv`。远端 v1.6.1 已提交一次训练后的参数与 CSV：当前最佳 PTH 记录的本地验证 AUROC 为 0.76063854、`best_epoch=0`，即训练未超越热启动基线；用户记录的官网成绩为 69.40。尚不能承诺 AUROC 超过 0.78。

## 为什么改

远端 2026-10-20 的训练日志显示，五模型训练时旧模型 ZIP 在另一台电脑上找不到，实际从随机参数开始。最好一轮的组合验证 AUC 为约 0.744，而用户原有 CNN 的历史本地记录曾达到约 0.760。五个从零学习的模型既慢，也不保证优于已经验证过的 CNN。因此这里选择**单个自有课堂 CNN**，把其自有旧权重 `model/seed_cnn.pth` 随代码一起提供，首次运行会先在验证集上测基线，再继续训练；不会下载或使用外部标注数据/预训练权重。

此前代码没有显式 `crop`，但 JPEG `draft` 预降采样和强制正方形缩放会损失细节/改变比例。本版完整解码 JPEG；训练时将整张图等比缩放后黑色补边，不裁剪。旧模型基线暂用其原来的 160×160 直接缩放预处理，以确保旧权重能正确评估。后续新模型用 256×256 等比补边训练；如果未超过旧基线，最佳 PTH 仍保留旧模型和旧预处理参数。

类别仍为 1–10 的十维多标签，`Predict_class` 中 `7;6;8` 三类都会设为阳性；损失为带温和平方根正类权重的 BCEWithLogitsLoss。训练使用 AdamW、梯度裁剪、验证 AUC 驱动的降学习率和连续十二轮不改善早停（保留远端 v1.6.1 调整）。每轮比较的是**按 Study 汇总后的十类 Macro-AUROC**，不按训练集准确率更新最佳模型。

## 操作

在项目根目录保留 `cxr_first/train.csv`、`cxr_first/valid.csv`、`cxr_first/test.csv`，以及 `cxr_first/train|valid|test/Subject_id/Study_id/Dicom_id.jpg`。数据集由主办方提供，已在 `.gitignore` 中排除。用 `deepStudy` 环境安装 `submission/code/requirements.txt` 中缺少的包；有 NVIDIA GPU 时建议安装与本机驱动兼容的 CUDA 版 PyTorch。

```powershell
python submission/code/train.py
python submission/code/predict.py
```

训练输出每轮 loss、accuracy、验证 AUC、验证 loss、学习率、与历史最佳 AUC 的比较，并每 20 秒输出实际进度。最佳参数写入 `submission/model/best_model.pth`；训练不会写提交 CSV。预测用该 PTH 中记录的图像大小/预处理方式，写 `submission/results/submission.csv`。输出列为 `Subject_id,Study_id,Predict_class,Probability`，每个 Study 的类别 1–10 各一行，保留原始概率，按本项目先前确认的十行格式。提交前应再次以官网最新模板核对。

运行轻量测试（只使用合成数据，不进行正式训练）：

```powershell
python -m unittest discover -s submission/code -p 'test_*.py' -v
```

## 研究依据与边界

- [XProtoNet，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Kim_XProtoNet_Diagnosis_in_Chest_Radiography_With_Global_and_Local_Explanations_CVPR_2021_paper.html)：胸片不同病灶依赖局部图像线索，支持保留完整影像和更高输入分辨率；**本版没有声称实现其原型网络**。
- [BoMD，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Chen_BoMD_Bag_of_Multi-label_Descriptors_for_Noisy_Chest_X-ray_Classification_ICCV_2023_paper.html)：胸片多标签与噪声标注值得单独处理；本版只可靠地读取全部多标签，没有照搬复杂损失。
- [Asymmetric Loss，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf)：多标签类别不平衡是重要问题；本版先使用更稳健、容易比较的平方根正类权重。
- [CheXNet](https://arxiv.org/abs/1711.05225) 与 [CheXpert](https://arxiv.org/abs/1901.07031) 给出胸片多标签学习背景，但在本赛题禁止外部训练数据的约束下，不直接套用其外部预训练权重。

公开仓库检索未验证到可直接用于**本届该数据集**的同题解答；其它 CheXpert 仓库常依赖外部数据或 ImageNet 预训练，不能据此直接“抄”到本赛题。本版的改动是可检验的候选方案，不是已实证的 0.78 分数。若首次训练后 AUC 仍不足 0.78，应优先检查逐类别 AUC、训练/验证标签比例、图像质量和验证集泄漏，再决定是否调整分辨率、增强及损失权重；不要只增加 epoch。
