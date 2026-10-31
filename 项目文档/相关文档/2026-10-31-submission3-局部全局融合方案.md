# submission3：Swin 局部特征与 ConvNeXt 全局特征

## 目的与现有基线

截图提出用轻量视觉 Transformer 提取局部特征，并用卷积模型提取全局特征。本实验将 Swin-T 的窗口注意力用于局部特征，把已经训练的 ConvNeXt-Tiny-384 用作冻结的全局分支；局部空间位置取逐类最大响应，再与 CNN 输出相加。复用 ConvNeXt 是因为其已训练分支的独立 valid AUC 为 0.79445027，在现有三个单分支中最高，且可缩短 8GB GPU 上的训练时间。Swin-T 约 28.3M 参数、4.49 GFLOPS，仍会增加训练和推理耗时。选择依据为 [Swin Transformer 原论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.pdf) 和 [Torchvision 官方模型表](https://docs.pytorch.org/vision/main/models.html)。这不是论文原模型的医学数据结论，能否提高胸片 AUC 必须实测。

当前 `submission2` 的三个 CNN 融合在独立 valid 上 Study macro AUC 为 0.79523418，用户报告官网 75.51 分。`submission3` 先复制这一份已评分 CSV 作安全基线。训练只读取官方 train；只在独立 valid 上保存 Swin-CNN 候选并选定预先限定的局部分支融合权重。测试集标签不参与任何训练和选择。

## 训练及动态参数

训练 Swin 最后阶段和新的局部分类头；ConvNeXt 保持冻结。Swin 输入 224×224，ConvNeXt 输入 384×384。官方 Swin ImageNet 权重取自 Torchvision `Swin_T_Weights.IMAGENET1K_V1`，SHA-256 为 `704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b`。

- `CXR_S3_EPOCHS`：本次追加轮次，默认 1，可分轮与其他 GPU 任务交替。
- `CXR_S3_INIT`：默认 `resume`，若存在候选则从最佳候选续训；设为 `imagenet` 可重新从官方权重开始。
- `CXR_S3_BATCH_SIZE`：批量，默认 2。
- `CXR_S3_ALPHA`：局部 logit 系数，默认 0.3。
- `CXR_S3_BACKBONE_LR`：Swin 后段学习率，默认 1e-6。
- `CXR_S3_HEAD_LR`：局部分类头学习率，默认 1e-4。
- `CXR_GPU_MEMORY_FRACTION`：本进程显存分配上限，默认 0.40。
- `CXR_MIN_FREE_GPU_MB`：启动显存门槛，默认 5000 MiB。
- `CXR_S3_BLEND_WEIGHTS`：最终验证用的局部分支融合比例，默认 `0.1,0.2,0.3,0.4`。

训练入口 `python submission3/code/train.py`；候选权重暂存于 `项目文档/训练记录/submission3/`，不直接覆盖正式模型。训练完成后设置 `CXR_S3_ACTION=finalize` 再执行相同入口；仅当四分支融合在相同独立 valid 指标上严格超过原三模型 AUC 时，才启用新模型并重新计算 `submission3/submission.csv`。否则保留原 CSV 与三模型推理配置，不将未达标候选误作提交结果。

在 8GB GPU 且有其他训练任务时，两个胸片训练进程串行运行；每次启动前复查空闲显存和其他进程。不能保证新模型一定改善 AUC 或官网分数。

## 2026-10-31 首轮记录

首轮从官方 Swin-T ImageNet 权重初始化，冻结同步后的 ConvNeXt 全局分支，使用完整 train 30,344 张、独立 valid 1,422 张；batch 2、局部 logit 系数 0.3、显存比例上限 0.40。训练耗时 575 秒，独立 valid Study macro AUC 为 **0.79688182**。这是新分支单独的指标；当时先将候选保存在项目文档，并保持正式三模型 CSV 不变，再进行下面的融合验证。

## 四模型融合结果

随后在同一独立 valid 上复算三模型基线与新局部全局分支，预先给定的局部分支比例网格选中 **0.2**；其余权重为 B3 0.16、ConvNeXt 0.48、DenseNet121 0.16。四模型 Study macro AUC 为 **0.79756304**，严格高于新三模型 0.79728330，因此晋升新分支并生成 `submission3/submission.csv`。新 CSV 有 1,414 个 Study、14,140 行，SHA-256 为 `6f3f69d110c3dcb7417063a7ea860c1d499d1fe691b2cb6d94a3cb5bbbcadfb2`；尚未取得官网成绩。模型与公开 Swin-T 原始权重合计 407,013,059 字节，低于 500 MB。整个过程没有读取测试标签。

## 第 2 轮续训

2026-10-31 从首轮最佳候选再训练 1 轮，仍只用 train 更新参数。该轮独立 valid Study macro AUC 为 **0.79637482**，低于候选最佳 0.79688182；因此没有替换模型、融合配置或预测 CSV。已保存的四模型 AUC 仍为 0.79756304，官网分数仍未知。

## 2026-10-31 B3 续训后的四模型选择

将 submission2 在独立 valid 上选出的新 B3 候选与三模型配置同步至 submission3，再在同一独立 valid 上复算。新三模型 Study macro AUC 为 **0.79769484**；局部全局分支融合比例 0.10 时，四模型 AUC 为 **0.79779081**，同时高于新三模型及上版四模型 0.79756304，故晋升四模型并重新生成 CSV。最终权重为 B3 0.18、ConvNeXt 0.63、DenseNet121 0.09、局部全局分支 0.10。新 CSV 有 14,140 行、1,414 个 Study，SHA-256 为 5d6c7b380073cd5d9b771e04e3a70faa37910b25bee13cbb91feed1b40839fca；尚无官网分数。测试标签未参与选模。

## 2026-10-31 官网评分

用户提供的官网截图显示：本版 CSV 于 2026-10-31 20:06:27 提交（ID 27519），得分 **75.73**。对应本地 CSV SHA-256 为 5d6c7b380073cd5d9b771e04e3a70faa37910b25bee13cbb91feed1b40839fca。截图中的文件名仅为 submission.csv，方案对应关系按用户说明记录；详见官网评分记录。
