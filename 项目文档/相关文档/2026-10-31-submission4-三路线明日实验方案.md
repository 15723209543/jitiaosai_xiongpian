# 明日三路线训练与两份提交选择

状态：2026-11-01 submission4 已完成四轮训练、独立 valid 选模和 CSV 预测；最佳 Study macro AUC 0.80064870，用户反馈官网得分 74.86，低于 submission2 的 75.75。

## 今天的可核验基线

- submission2：官网 75.75；独立 valid Study macro AUC 0.79769484。
- submission3：官网 75.73；独立 valid Study macro AUC 0.79779081。
- 官方 train 30,344 图 / 18,513 Study，valid 1,422 图 / 859 Study。只用 train 更新参数，独立 valid 选模，不用 test 标签调参。

## 明天三条候选路线

1. submission2：从今天三模型出发，做 Study 均衡训练目标或同架构检查点平均的单因素实验；只有独立 valid AUC 严格高于 0.79769484 才替换该目录模型与 CSV。
2. submission3：保留四模型权重作为起点，研究同一 Study 多图的概率平均、logit 平均等预设聚合候选；只有独立 valid AUC 严格高于 0.79779081 才替换该目录模型与 CSV。
3. submission4：新路线，ConvNeXt-Tiny 的空间特征 + 十个可学习标签查询头，按 Study 组批，训练时最多取每 Study 两张图并让每个 Study 贡献一次损失；验证和预测使用该 Study 全部图片并平均 logits。骨干从本项目仅用官方 train 训练得到的 ConvNeXt 权重初始化。标签查询的想法参考 CVPR 2021 C-Tran，代码独立编写；初始仅解冻 ConvNeXt 最后阶段，其他阶段冻结，8GB GPU 上默认 Study batch 2、CUDA 显存比例上限 0.40、启动空闲门槛 5000 MiB。

明天三路串行使用 GPU，并与青眼病训练协调；记录每次训练的固定划分、种子、权重、验证 AUC、耗时及显存。先在相同独立 valid Study macro AUC 上排出三路，选最高两路生成并核验各自 CSV、模型、配置、申明清单和预测耗时，再提交官网。官网分数不可预先保证。若新方案未超过今天的基线，明确报告未提分，不将今天的 CSV 冒充成新结果，也不把测试集评分用于调参。

## submission4 来源和运行

论文：Lanchantin et al., General Multi-Label Image Classification With Transformers, CVPR 2021，https://openaccess.thecvf.com/content/CVPR2021/html/Lanchantin_General_Multi-Label_Image_Classification_With_Transformers_CVPR_2021_paper.html 。本实现为针对十类别和本地 ConvNeXt 的简化标签查询头，并非论文原代码直接复制。ConvNeXt 源权重来自 submission2 的已训练候选；ImageNet 原始权重来自 torchvision，使用其 BSD-3-Clause 许可。

从仓库根目录运行：

```powershell
$env:CXR_S4_EPOCHS='4'
$env:CXR_S4_STUDY_BATCH='2'
$env:CXR_GPU_MEMORY_FRACTION='0.40'
$env:CXR_MIN_FREE_GPU_MB='5000'
python submission4/code/train.py
python submission4/code/predict.py
python submission4/cost.py pictures_100 pictures_5
```

正式训练后生成 `model/best_study_query.pth`、`model/study_query_config.json` 和 `submission.csv`，再更新 `模型核验材料与数据申明清单.xlsx`。当前已生成训练完成的 checkpoint 与 CSV；用户反馈官网得分 74.86。
