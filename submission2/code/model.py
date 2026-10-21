"""沿用本人最佳课堂 CNN；只调整输入预处理，不引入外部预训练数据。"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.transforms import functional as F
from PIL import Image, ImageOps

from utils import CLASS_NUM, read_image


class ImageDataset(Dataset):
    """复用课堂 Dataset；新增完整解码与等比补边，不做任何裁剪。"""

    def __init__(self, records, image_size=320, mode="letterbox", labeled=True, augment=False):
        """自写：mode=legacy 用于旧权重基线；letterbox 保留完整胸片比例。"""
        self.records, self.image_size, self.mode = list(records), int(image_size), mode
        self.labeled, self.augment = labeled, augment
        if not self.records or self.image_size < 32 or mode not in ("legacy", "letterbox"):
            raise ValueError("数据为空、尺寸过小或预处理模式错误")

    def __len__(self):
        """复用课堂 Dataset；返回图片数。"""
        return len(self.records)

    def __getitem__(self, index):
        """复用课堂 Dataset；返回图片、全部十维标签和检查 ID。"""
        record = self.records[index]
        image = read_image(record["image_path"])
        if self.mode == "legacy":
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        else:
            # contain/补边只缩小，不丢掉图像上下或左右的任何区域。
            image = ImageOps.contain(image, (self.image_size, self.image_size), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
            canvas.paste(image, ((self.image_size - image.width) // 2,
                                 (self.image_size - image.height) // 2))
            image = canvas
        if self.augment and torch.rand(()) < 0.5:
            image = F.hflip(image)  # 左右翻转仍保留完整胸片；不使用随机裁剪。
        tensor = F.normalize(F.to_tensor(image), [0.5] * 3, [0.5] * 3)
        if self.labeled:
            return tensor, torch.as_tensor(record["labels"], dtype=torch.float32), record["subject_id"], record["study_id"]
        return tensor, record["subject_id"], record["study_id"]


class ClassroomCNN(nn.Module):
    """原样复用 submission/code/model.py 的 cnn_v2 四层卷积网络。"""

    def __init__(self, output_dim=CLASS_NUM, dropout=0.3):
        """原样复用此前最高分 CNN 的层名与维度，兼容旧 PTH。"""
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
        """原样复用此前课堂 CNN 的卷积、激活、池化及全连接顺序。"""
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool4(torch.relu(self.bn4(self.conv4(x))))
        x = self.adaptive_pool(x)
        x = x.reshape(x.size(0), -1)
        x = self.dropout(torch.relu(self.linear1(x)))
        x = self.dropout(torch.relu(self.linear2(x)))
        return self.output(x)


if __name__ == "__main__":
    model = ClassroomCNN()
    print("cnn_v2 参数量: %d" % sum(p.numel() for p in model.parameters()))
