import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.models import convnext_tiny, densenet121, efficientnet_b0, efficientnet_b3, resnet18, resnet34, resnet50, swin_t
from torchvision.transforms import ColorJitter, Compose, Normalize, Resize, ToTensor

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
            # 修改：去掉可能移动或截断胸片边缘的仿射增强；仅轻微改变成像亮度和对比度。
            transforms.append(ColorJitter(brightness=0.08, contrast=0.08))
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
    def __init__(self, output_dim=CLASS_NUM, dropout=0.2, architecture="resnet18", stem="standard",
                 input_normalization="legacy"):
        """Torchvision 骨干网络，分类头改为十个独立标签。"""
        super().__init__()
        builders = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}
        if architecture not in {*builders, "densenet121", "efficientnet_b0", "efficientnet_b3", "convnext_tiny"} or stem not in {"standard", "small"}:
            raise ValueError("不支持的网络结构或输入端类型。")
        self.architecture = architecture
        self.stem = stem
        if input_normalization not in {"legacy", "imagenet"}:
            raise ValueError("输入归一化必须为 legacy 或 imagenet。")
        self.input_normalization = input_normalization
        if architecture == "densenet121":
            if stem != "standard":
                raise ValueError("DenseNet121 只支持 standard 输入端。")
            self.backbone = densenet121(weights=None)
            features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, output_dim))
            return
        if architecture == "convnext_tiny":
            if stem != "standard":
                raise ValueError("ConvNeXt-Tiny 只支持 standard 输入端。")
            self.backbone = convnext_tiny(weights=None)
            features = self.backbone.classifier[-1].in_features
            # 保留预训练的 LayerNorm，只替换末端千分类线性层。
            self.backbone.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, output_dim))
            return
        if architecture in {"efficientnet_b0", "efficientnet_b3"}:
            if stem != "standard":
                raise ValueError("EfficientNet 只支持 standard 输入端。")
            self.backbone = (efficientnet_b3 if architecture == "efficientnet_b3" else efficientnet_b0)(weights=None)
            features = self.backbone.classifier[-1].in_features
            self.backbone.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, output_dim))
            return
        self.backbone = builders[architecture](weights=None)
        if stem == "small":
            self.backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
            self.backbone.maxpool = nn.MaxPool2d(2, 2)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, output_dim))

    def forward(self, x):
        """ImageNet 骨干使用对应归一化，兼容原有 ResNet 输入。"""
        if self.architecture in {"densenet121", "efficientnet_b0", "efficientnet_b3", "convnext_tiny"} or self.input_normalization == "imagenet":
            # 修改：数据集仍按旧 CNN 的 0.5/0.5 归一化；ImageNet 初始化的模型在入口转换到官方均值方差。
            mean = x.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = x.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            x = (x * 0.5 + 0.5 - mean) / std
        return self.backbone(x)


class LocalGlobalModel(nn.Module):
    """Swin-T window tokens detect local findings; a frozen ConvNeXt supplies global context."""

    def __init__(self, cnn, alpha=0.3):
        super().__init__()
        if not 0 < alpha <= 2:
            raise ValueError('CXR_S3_ALPHA must be in (0, 2].')
        self.cnn = cnn.eval()
        for parameter in self.cnn.parameters():
            parameter.requires_grad_(False)
        self.swin = swin_t(weights=None)
        self.swin.head = nn.Identity()
        for name, parameter in self.swin.named_parameters():
            parameter.requires_grad_(name.startswith('features.7.') or name.startswith('norm.'))
        self.local_head = nn.Linear(768, CLASS_NUM)
        nn.init.zeros_(self.local_head.weight)
        nn.init.zeros_(self.local_head.bias)
        self.alpha = float(alpha)

    def train(self, mode=True):
        super().train(mode)
        self.cnn.eval()
        self.swin.features[:7].eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            global_logits = self.cnn(x)
        local = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        mean = local.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = local.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        local = (local * 0.5 + 0.5 - mean) / std
        tokens = self.swin.norm(self.swin.features(local))
        local_logits = self.local_head(tokens).amax(dim=(1, 2))
        return global_logits + self.alpha * local_logits


if __name__ == "__main__":
    from utils import ARCHITECTURE, DROPOUT, STEM
    model = ImageModel(dropout=DROPOUT, architecture=ARCHITECTURE, stem=STEM)
    print(model)
    print("模型参数量: %d" % sum(p.numel() for p in model.parameters()))
