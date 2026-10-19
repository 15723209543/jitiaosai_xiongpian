"""三种 CCF A 类论文网络结构；每个网络独立输出十个多标签 logits。"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models import DenseNet, efficientnet_b0, resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from utils import CLASS_NUM, load_records, read_image


MODEL_NAMES = ("resnet18", "densenet_lite", "efficientnet_b0")


class ImageDataset(Dataset):
    """来源：改写课堂 CNN todo1；逐张读取本赛题的多标签胸片。"""

    def __init__(self, records, image_size=160, labeled=True):
        """来源：复用 submission2 的数据接口；图像统一缩放和标准化。"""

        self.records = list(records)
        self.labeled = bool(labeled)
        self.image_size = int(image_size)
        if not self.records or self.image_size <= 0:
            raise ValueError("数据记录不能为空，image_size 必须大于0。")
        self.transform = Compose([
            Resize((self.image_size, self.image_size)),
            ToTensor(),
            Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        """来源：复用课堂 Dataset 写法；返回图片数。"""

        return len(self.records)

    def __getitem__(self, index):
        """来源：改写课堂 Dataset 写法；返回图片、十维标签及检查 ID。"""

        record = self.records[index]
        image = self.transform(read_image(record["image_path"], self.image_size))
        if self.labeled:
            labels = torch.tensor(record["labels"], dtype=torch.float32)
            return image, labels, record["subject_id"], record["study_id"]
        return image, record["subject_id"], record["study_id"]


def create_dataset(train_csv, valid_csv, train_image_dir, valid_image_dir, image_size=160):
    """来源：复用 submission2 的官方数据清单接口，分别建立训练和验证集。"""

    train_records = load_records(train_csv, train_image_dir, labeled=True)
    valid_records = load_records(valid_csv, valid_image_dir, labeled=True)
    return (
        ImageDataset(train_records, image_size, labeled=True),
        ImageDataset(valid_records, image_size, labeled=True),
    )


class ImageModel(nn.Module):
    """来源：CVPR 2016 ResNet、CVPR 2017 DenseNet、ICML 2019 EfficientNet。"""

    def __init__(self, name, output_dim=CLASS_NUM, dropout=0.3):
        """来源：依据三篇论文的 torchvision 实现替换分类头；不使用外部预训练权重。"""

        super().__init__()
        if name == "resnet18":
            backbone = resnet18(weights=None)
            backbone.fc = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(backbone.fc.in_features, output_dim)
            )
        elif name == "densenet_lite":
            # 修改：保留 DenseNet 密集连接，缩短四个密集块并将增长率降至16，以适配纯 CPU 训练。
            backbone = DenseNet(growth_rate=16, block_config=(4, 8, 12, 8), num_init_features=32)
            backbone.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(backbone.classifier.in_features, output_dim)
            )
        elif name == "efficientnet_b0":
            backbone = efficientnet_b0(weights=None)
            backbone.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(backbone.classifier[-1].in_features, output_dim)
            )
        else:
            raise ValueError("不支持的模型: %s" % name)
        self.backbone = backbone

    def forward(self, x):
        """来源：复用课堂 CNN 的前向传播接口；返回未经过 sigmoid 的 logits。"""

        return self.backbone(x)


if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        model = ImageModel(model_name)
        print("%s 参数量: %d" % (
            model_name, sum(parameter.numel() for parameter in model.parameters())
        ))
