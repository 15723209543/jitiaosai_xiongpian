"""课堂 CNN 加四种论文网络；每个网络独立输出十个多标签 logits。"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models import DenseNet, efficientnet_b0, regnet_y_400mf, resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from utils import CLASS_NUM, load_records, read_image


MODEL_NAMES = ("cnn_v2", "resnet18", "densenet_lite", "efficientnet_b0", "regnet_y_400mf")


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


class ClassroomCNN(nn.Module):
    """来源：原样复用 submission/code/model.py 的 cnn_v2 四层卷积结构。"""

    def __init__(self, output_dim=CLASS_NUM, dropout=0.3):
        """来源：复用用户最后可用的 CNN；保留卷积与全连接层的原命名。"""

        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 0)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2, 0)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 0)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2, 0)
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 0)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2, 0)
        self.conv4 = nn.Conv2d(64, 128, 3, 1, 0)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool4 = nn.MaxPool2d(2, 2, 0)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.linear1 = nn.Linear(128 * 3 * 3, 256)
        self.linear2 = nn.Linear(256, 128)
        self.output = nn.Linear(128, output_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """来源：原样复用 submission/code/model.py 的 cnn_v2 前向传播。"""

        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.adaptive_pool(x)
        x = x.reshape(x.size(0), -1)
        x = self.dropout(torch.relu(self.linear1(x)))
        x = self.dropout(torch.relu(self.linear2(x)))
        return self.output(x)


class ImageModel(nn.Module):
    """来源：组合用户 cnn_v2 与 submission3 三模型，并新增 CVPR 2020 RegNet。"""

    def __init__(self, name, output_dim=CLASS_NUM, dropout=0.3):
        """来源：复用课堂/论文结构；分类头改为十维，不使用外部预训练权重。"""

        super().__init__()
        if name == "cnn_v2":
            backbone = ClassroomCNN(output_dim, dropout)
        elif name == "resnet18":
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
        elif name == "regnet_y_400mf":
            backbone = regnet_y_400mf(weights=None)
            backbone.fc = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(backbone.fc.in_features, output_dim)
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
