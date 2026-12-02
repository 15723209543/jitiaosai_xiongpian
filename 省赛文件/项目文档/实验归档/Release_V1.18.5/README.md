# 历史提交 ZIP 归档

标签：`V1.18.5`。四份 ZIP 是目录搬迁前的完整本地快照，包含各目录原有的模型、代码、CSV、表格及小 ZIP；没有从测试标签调参。ZIP 使用无损存储，内层保留原目录名。文件数、字节数及 SHA-256 见 `manifest.json`。

| Release 文件 | 原目录 | 已知官网成绩 | 说明 |
| --- | --- | ---: | --- |
| `legacy_submission.zip` | 旧 `submission` | 74.02 | 早期双模型提交 |
| `legacy_submission2.zip` | `submission2` | 75.75 | B3、ConvNeXt、DenseNet 三模型融合 |
| `legacy_submission3.zip` | `submission3` | 75.73 | 加入 Swin 局部分支的四模型实验 |
| `legacy_submission4.zip` | `submission4` | 74.86 | Study 级 ConvNeXt 查询注意力方案 |

成绩对应关系来自用户先前提供的官网截图与文字；每个 ZIP 保留的是目录迁移当时的完整状态，不能仅凭目录名将其中每个中间文件都对应到同一官网分数。
