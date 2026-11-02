# submission_new：8GB GPU 分阶段复现记录

2026-11-02 从远端 `06cfb19` 拉取 `submission_new`。用户提供的《胸片项目完整实验与提交报告_第1至21轮.md》记载第18轮三成员 EfficientNetV2-S 官网 78.01；远端只有代码和方案，没有该分数的训练权重、原始 runtime 或原始分组清单。用户确认没有原权重，必须从官方非医学 ImageNet 权重重新训练。官方 `efficientnet_v2_s-dd5fe13b.pth` 已下载并经代码中完整 SHA-256 `dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74` 核验。

## 与参考训练的资源差异

参考方案在 RTX 4090 24GiB 上，以 Study batch 24，三份模型各训练 7 轮、SAM 每步两次前后向。当前机器为 RTX 5060 Laptop 8GiB，竞赛环境位于 `D:/cxr_competition_env/Scripts/python.exe`，Python 3.12.7、torch 2.10.0+cu130、torchvision 0.25.0+cu130。单批探针（384px，真实 EfficientNetV2-S + SAM，0.5 显存比例上限）记录：2 张合成图首步 3.635 秒、4 张图第二步 1.978 秒，后者 PyTorch 峰值分配约 1345MiB。这个探针不含真实图片解码；不能用来宣称完整训练速度。batch 24 在 8GB 上不可照用，改小批量会改变优化路径，因此本机结果只能称为同配方分阶段复现，不能称为逐值复得 78.01。

## 今天的执行边界

1. 与青眼病任务串行使用 GPU。青眼病任务先跑，明确释放后才启动胸片；胸片 DataLoader 最多 2 workers、torch 最多 4 CPU 线程，启动空闲显存至少 5000MiB，并设置本进程显存比例上限。
2. `train.py` 新增每轮原子保存的本地检查点，含模型、EMA、优化器、GradScaler 和随机流；`CXR_NEW_RESUME=1` 可从已完成轮次继续。开发阶段可通过 `CXR_NEW_MEMBER=D1`、`CXR_NEW_STOP_AFTER_EPOCH=1` 先跑一轮并在独立 official valid 上记录 AUC。开发候选 CSV 只能写到独立的项目文档路径，不能覆盖正式 `submission/submission.csv`。
3. 开发候选只用 official train 更新权重、official valid 评估；最终参考版必须重新从 ImageNet 开始，固定三个成员各 7 轮且 train+valid 全量训练，不能把已参与开发选择的权重冒称为参考报告的最终全量权重。全量版没有独立 valid AUC，不能用已并入训练的 valid 选 checkpoint。
4. 20:30 前若三成员尚未完成，保留本地检查点和已完成的真实指标，明确报告完成轮数；不生成或推送伪装为 78.01 的正式 CSV。已获官网 75.75 的 `submission2` 保持不变。

## 分阶段运行示例

```powershell
$env:CXR_NEW_STAGE='develop'
$env:CXR_NEW_MEMBER='D1'
$env:CXR_NEW_EPOCHS='7'
$env:CXR_NEW_STOP_AFTER_EPOCH='1'
$env:CXR_NEW_BATCH_SIZE='8'
$env:CXR_NEW_RESUME='1'
$env:CXR_NUM_THREADS='4'
$env:CXR_NUM_WORKERS='2'
$env:CXR_MIN_FREE_GPU_MB='5000'
$env:CXR_GPU_MEMORY_FRACTION='0.65'
& 'D:/cxr_competition_env/Scripts/python.exe' submission_new/code/train.py
```

以上 batch 8 仍需在正式启动前通过真实多视图单批显存探针；如果超出显存上限则降低批量，并重新估算时间。若已有开发检查点且要续跑第 2 轮，将 `CXR_NEW_STOP_AFTER_EPOCH` 改为 `2`，保留其他关键参数并设置 `CXR_NEW_RESUME=1`。开发候选的 CSV 必须显式指定 `CXR_NEW_CANDIDATE_PATH` 和 `CXR_NEW_OUTPUT`（项目文档内），推理代码会拒绝把候选写成正式 `submission/submission.csv`。

## 2026-11-02 实际训练与阶段候选（北京时间）

- D1：官方 train 18,513 Study 训练 7/7 轮，官方 valid 859 Study 的最佳 macro AUROC 0.81182459（第 7 轮）。
- D2：独立 ImageNet 初始化，按相同划分训练 7/7 轮，最佳 macro AUROC 0.80920734（第 7 轮）。
- D1 与 D2 的 Study 级十类概率等权平均，在同一 official valid 上的 macro AUROC 为 0.81249559。该数值只作开发期模型选择；未使用 test 标签。
- 两份开发检查点分别为 `项目文档/训练记录/submission/检查点/develop_D1.pth` 和 `develop_D2.pth`，包含优化器与随机流，因体积大且非最终提交权重而保持本地 Git 忽略。
- 两份 test 推理于 19:37–19:38 完成。阶段融合文件 `项目文档/训练记录/submission/开发候选/D1_D2_epoch7_ensemble_candidate.csv` 共 1,414 Study、14,140 行，每 Study 十类概率完整，SHA-256 `b9fd32eec9e6f754e6658de29a2f2c4694f74ae311a2cf1b9e27af6a6a79b8d8`。它是可供官网试分的阶段候选，**不是**报告中 D1/D2/E1 三成员全量训练后的 78.01 分模型；官网分数尚未知。正式 `submission/submission.csv` 未创建，已评分 `submission2` 保持不变。
- 青眼病任务先占用 GPU，明确释放后胸片训练；19:34–19:36 将 GPU 交还青眼病进行短测试，结束后收回。全程未结束对方进程。

## 21:10 收尾

E1 于 20:55 从独立 ImageNet 初始化，按相同官方 train/valid 划分完成第 1/7 轮；valid Study macro AUROC 为 0.75168566，进度检查点保存在 `项目文档/训练记录/submission/检查点/develop_E1.pth`。按 D1、D2、E1 等权概率融合，valid AUC 为 0.80882109，低于 D1+D2 等权的 0.81249559；给 E1 5% 或 10% 权重也分别只有 0.81220176、0.81181802。因此不使用首轮 E1 替换阶段候选。E1 尚有 6 轮待续训，不能称为三成员方案完成。训练于 21:10 左右结束，没有继续占用 GPU。

## 提交目录 CSV 位置修正

用户于 2026-11-02 明确要求 CSV 放在比赛提交目录规定位置。已将上述经核验的两成员阶段候选原样复制为 `submission/submission.csv`；两份文件 SHA-256 同为 `b9fd32eec9e6f754e6658de29a2f2c4694f74ae311a2cf1b9e27af6a6a79b8d8`。先前“不生成正式目录 CSV”是复制前的时间盒约束，现以用户的新指示为准。该 CSV 仍只是阶段预测，官网成绩未知；`model/` 未包含对应的已训练双成员权重，不能将此目录宣称为完整的三成员可复现提交包。

## 77.70 分与目录更名

用户提供的官网截图显示：2026-11-02 21:22:25，提交 ID 29697，`submission.csv` 得分 77.70。该 CSV SHA-256 为 `b9fd32eec9e6f754e6658de29a2f2c4694f74ae311a2cf1b9e27af6a6a79b8d8`，是 D1+D2 两成员等权开发模型；不同于参考报告三成员全量重训的 78.01。为使当前评分版本可复验，已从本地最佳检查点提取两份权重打包为 `submission/model/model.pt`，保留已评分 CSV 原字节。用部署模型重跑测试集 14,140 行，Study 与类别顺序完全一致，概率最大绝对差约 1e-10（分别舍入再平均与平均再舍入造成）。`submission_new/` 已更名为唯一提交目录 `submission/`，训练记录同步更名。
