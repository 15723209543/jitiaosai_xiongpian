# 导包
import torch                                    # PyTorch 框架，封装张量操作
import torch.nn as nn                           # neural network，封装神经网络操作
from torch.utils.data import Dataset            # 数据集对象
from torchvision.models import resnet18         # torchvision 的 ResNet-18 网络结构
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from utils import CLASS_NUM, load_records, read_image


# model.py 右键运行时只打印正式十分类模型结构和参数数量。
DEBUG_CLASS_NUM = CLASS_NUM


# todo 1. 定义数据集，完成“图片路径 -> 张量 -> 数据集”。
class ImageDataset(Dataset):

    # 1. 初始化数据集成员。
    def __init__(self, records, image_size=160, labeled=True):
        """来源：本项目自行编写；保存官方图片记录并复用课堂 ToTensor 预处理。"""

        # 1.1 保存数据和是否包含真实标签。
        self.records = list(records)
        self.labeled = bool(labeled)
        self.image_size = int(image_size)
        if not self.records:
            raise ValueError("数据集中没有图片记录。")
        if self.image_size <= 0:
            raise ValueError("image_size 必须大于0。")

        # 1.2 修改①：比赛图片尺寸不固定，统一缩放；复用 ANN 的标准化优化思路。
        self.transform = Compose([
            Resize((self.image_size, self.image_size)),
            ToTensor(),
            Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    # 2. 返回数据集中的图片数量。
    def __len__(self):
        """来源：复用 PyTorch Dataset 的课堂写法；返回当前图片数量。"""

        return len(self.records)

    # 3. 根据下标读取一张图片。
    def __getitem__(self, index):
        """来源：改写课堂 Dataset 用法；返回图片、标签及 Study 聚合所需 ID。"""

        record = self.records[index]
        x = self.transform(read_image(record["image_path"], self.image_size))

        # 3.2 修改②：多标签训练返回十维 y，并保留患者和检查 ID。
        if self.labeled:
            y = torch.tensor(record["labels"], dtype=torch.float32)
            return x, y, record["subject_id"], record["study_id"]

        # 3.3 无标签测试集只返回图片和两个 ID，不伪造 y。
        return x, record["subject_id"], record["study_id"]


# todo 1. 定义函数，构建官方训练集和验证集。
def create_dataset(
    train_csv,
    valid_csv,
    train_image_dir,
    valid_image_dir,
    image_size=160,
):
    """来源：改写课堂 CNN todo1；按比赛路径分别建立训练集和验证集。"""

    # 1. 修改③：官方训练图片和验证图片分别位于 train、valid 文件夹。
    train_records = load_records(train_csv, train_image_dir, labeled=True)
    valid_records = load_records(valid_csv, valid_image_dir, labeled=True)

    # 2. 把训练数据和验证数据封装成 PyTorch 数据集。
    train_dataset = ImageDataset(train_records, image_size, labeled=True)
    valid_dataset = ImageDataset(valid_records, image_size, labeled=True)

    # 3. 返回结果。
    return train_dataset, valid_dataset


class ImageModel(nn.Module):
    """来源：基于 torchvision ResNet-18；输出层改为比赛要求的十个多标签 logits。"""

    def __init__(self, output_dim=CLASS_NUM, dropout=0.5):
        """来源：本项目自行改写；保留 ResNet-18 主干并替换最后的全连接层。"""

        super().__init__()
        self.backbone = resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, output_dim),
        )

    def forward(self, x):
        """来源：复用课堂 CNN 的 forward 写法；完成一次前向传播。"""

        return self.backbone(x)


# 测试入口：只打印模型结构和参数数量，不读取数据、不训练。
if __name__ == "__main__":
    model = ImageModel(DEBUG_CLASS_NUM)
    print(model)
    print("模型参数量: %d" % sum(parameter.numel() for parameter in model.parameters()))
