"""
案例:
    使用课堂 CNN 完成胸部 X 光多标签分类。

CNN案例的实现步骤:
    todo 1. 构建数据集。
    todo 2. 搭建卷积神经网络。

优化依据:
    day07 CNN 基础案例测试 Acc 为 0.57；课件通过增加卷积通道和全连接参数、
    Dropout、lr=1e-4 将案例 Acc 提升到 0.93。本项目仍以 CNN 为模板，ANN
    只提供“增加网络深度”和标准化的优化思路。
"""

# 导包
import torch                                    # PyTorch 框架，封装张量操作
import torch.nn as nn                           # neural network，封装神经网络操作
from torch.utils.data import Dataset            # 数据集对象
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from utils import CLASS_NUM, load_records, read_image


# model.py 右键运行时只打印正式十分类模型结构和参数数量。
DEBUG_CLASS_NUM = CLASS_NUM


# todo 1. 定义数据集，完成“图片路径 -> 张量 -> 数据集”。
class ImageDataset(Dataset):
    """来源：改写复用 `day07/01_CNN案例_图像分类.py` todo1；CIFAR10 改为官方 CSV 图片。"""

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

        # 3.1 获取图片路径并转成课堂 CNN 使用的张量。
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
    """来源：改写课堂 CNN todo1；直接使用官方 train/valid，不再随机划分。"""

    # 1. 修改③：官方训练图片和验证图片分别位于 train、valid 文件夹。
    train_records = load_records(train_csv, train_image_dir, labeled=True)
    valid_records = load_records(valid_csv, valid_image_dir, labeled=True)

    # 2. 把训练数据和验证数据封装成 PyTorch 数据集。
    train_dataset = ImageDataset(train_records, image_size, labeled=True)
    valid_dataset = ImageDataset(valid_records, image_size, labeled=True)

    # 3. 返回结果。
    return train_dataset, valid_dataset


# todo 2. 搭建卷积神经网络。
class ImageModel(nn.Module):
    """来源：以 `day07/01_CNN案例_图像分类.py` todo2 为模板；按 ANN/课件思路增加深度。"""

    # 1. 初始化父类成员，搭建神经网络。
    def __init__(self, output_dim=CLASS_NUM, dropout=0.5):
        """来源：CNN 卷积/池化/全连接写法原样迁移；新增层均在代码旁标明。"""

        # 1.1 初始化父类成员。
        super().__init__()

        # 1.2 搭建神经网络。
        # 修改①：保留课堂卷积写法，将通道设为16，减少大尺寸胸片的计算量。
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 0)
        self.pool1 = nn.MaxPool2d(2, 2, 0)

        # 修改②：保持课堂“卷积 + 池化”，第2层输出通道为32。
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 0)
        self.pool2 = nn.MaxPool2d(2, 2, 0)

        # 修改③：参考优化 ANN“增加网络深度”，保留第3层并把通道增加到64。
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 0)
        self.pool3 = nn.MaxPool2d(2, 2, 0)

        # 修改④：比赛图片不是课堂固定 32*32，统一为全连接层需要的 6*6。
        self.adaptive_pool = nn.AdaptiveAvgPool2d((6, 6))

        # 修改⑤：保留优化版多层全连接，将宽度压缩到1024、512，减少无效参数。
        self.linear1 = nn.Linear(64 * 6 * 6, 1024)
        self.linear2 = nn.Linear(1024, 512)

        # 参考优化 ANN 仍保留第3个全连接层。
        self.linear3 = nn.Linear(512, 128)

        # 输出层：修改为主办方固定的10个病变标签。
        self.output = nn.Linear(128, output_dim)

        # 修改⑥：复用 CNN Markdown 的 Dropout，缓解训练过拟合。
        self.dropout = nn.Dropout(p=dropout)

    # 2. 定义前向传播。
    def forward(self, x):
        """来源：课堂 CNN forward 原样迁移；仅按新增层顺序补入 conv3、linear3。"""

        # 第1层：卷积层(加权求和) + 激励层(激活函数) + 池化层(降维)。
        x = self.pool1(torch.relu(self.conv1(x)))

        # 第2层：卷积层(加权求和) + 激励层(激活函数) + 池化层(降维)。
        x = self.pool2(torch.relu(self.conv2(x)))

        # 修改③对应：新增第3层卷积，写法与前两层完全一致。
        x = self.pool3(torch.relu(self.conv3(x)))
        x = self.adaptive_pool(x)

        # 全连接层只能处理二维数据，根据当前批次数量自动拉平。
        x = x.reshape(x.size(0), -1)

        # 全连接层：加权求和 + ReLU；Dropout 复用 CNN 优化代码。
        x = torch.relu(self.linear1(x))
        x = self.dropout(x)
        x = torch.relu(self.linear2(x))
        x = self.dropout(x)

        # 修改⑤对应：新增全连接层，仍然使用加权求和 + ReLU。
        x = torch.relu(self.linear3(x))

        # 多标签损失会处理 sigmoid，所以模型这里只做输出层加权求和。
        return self.output(x)


# 测试入口：只打印模型结构和参数数量，不读取数据、不训练。
if __name__ == "__main__":
    model = ImageModel(DEBUG_CLASS_NUM)
    print(model)
    print("模型参数量: %d" % sum(parameter.numel() for parameter in model.parameters()))
