import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models import resnet18, resnet34, resnet50
from torchvision.transforms import Compose, Normalize, RandomAffine, Resize, ToTensor, InterpolationMode

from utils import CLASS_NUM, load_records, read_image


class ImageDataset(Dataset):
    def __init__(self, records, image_size=224, labeled=True, augment=False):
        self.records = list(records)
        self.labeled = bool(labeled)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        if not self.records or self.image_size < 32:
            raise ValueError("数据集不能为空，图像尺寸必须至少为32。")
        transforms = [Resize((self.image_size, self.image_size))]
        if self.augment:
            transforms.append(RandomAffine(
                degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05),
                interpolation=InterpolationMode.BILINEAR, fill=128,
            ))
        transforms.extend([ToTensor(), Normalize([0.5] * 3, [0.5] * 3)])
        self.transform = Compose(transforms)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        x = self.transform(read_image(record["image_path"], self.image_size))
        if self.labeled:
            y = torch.tensor(record["labels"], dtype=torch.float32)
            return x, y, record["subject_id"], record["study_id"]
        return x, record["subject_id"], record["study_id"]


def create_dataset(train_csv, valid_csv, train_image_dir, valid_image_dir, image_size=224, augment=False):
    training = load_records(train_csv, train_image_dir, labeled=True)
    validation = load_records(valid_csv, valid_image_dir, labeled=True)
    return (
        ImageDataset(training, image_size, labeled=True, augment=augment),
        ImageDataset(validation, image_size, labeled=True, augment=False),
    )


class ImageModel(nn.Module):
    def __init__(self, output_dim=CLASS_NUM, dropout=0.2, architecture="resnet18", stem="standard"):
        super().__init__()
        builders = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}
        if architecture not in builders or stem not in {"standard", "small"}:
            raise ValueError("不支持的 ResNet 结构或输入端类型。")
        self.architecture = architecture
        self.stem = stem
        self.backbone = builders[architecture](weights=None)
        if stem == "small":
            self.backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
            self.backbone.maxpool = nn.MaxPool2d(2, 2)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, output_dim))

    def forward(self, x):
        return self.backbone(x)


if __name__ == "__main__":
    from settings import ARCHITECTURE, DROPOUT, STEM
    model = ImageModel(dropout=DROPOUT, architecture=ARCHITECTURE, stem=STEM)
    print(model)
    print("模型参数量: %d" % sum(p.numel() for p in model.parameters()))
