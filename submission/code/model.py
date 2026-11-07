"""EfficientNetV2-S 与 Study 级视图聚合；三成员不共享训练权重。"""

import hashlib
import os
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import convnext_tiny, efficientnet_v2_s
from torchvision.transforms import ColorJitter, Compose, Normalize, RandomAffine, ToTensor

from utils import CLASS_NUM, PRETRAIN_PATH, PRETRAIN_SHA256, PRETRAIN_URL, read_image


def ensure_pretrain(path=PRETRAIN_PATH):
    """自编：核对官方非医学 ImageNet 权重 SHA；缺失时从公开地址下载。"""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".download")
        try:
            print(f"下载官方 ImageNet 权重：{PRETRAIN_URL}", flush=True)
            urllib.request.urlretrieve(PRETRAIN_URL, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != PRETRAIN_SHA256:
                raise ValueError("公开预训练权重 SHA-256 不匹配")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"预训练文件仍是 Git LFS 指针：{path}")
    with path.open("rb") as stream:
        actual_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_sha256 != PRETRAIN_SHA256:
        raise ValueError(f"预训练权重 SHA-256 不匹配：{path}")
    return path


def create_model(pretrained=False, dropout=0.2):
    """自编：Torchvision EfficientNetV2-S 主体；十类头分别随机初始化。"""
    model = efficientnet_v2_s(weights=None)
    if pretrained:
        source = torch.load(ensure_pretrain(), map_location="cpu", weights_only=True)
        model.load_state_dict(source, strict=True)
    features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, CLASS_NUM))
    return model


class ConvNeXtCandidate(nn.Module):
    """沿用旧候选权重的结构；输入由当前 StudyDataset 统一做 ImageNet 归一化。"""

    def __init__(self, dropout=0.2):
        super().__init__()
        self.backbone = convnext_tiny(weights=None)
        features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Sequential(nn.Dropout(dropout),
                                                       nn.Linear(features, CLASS_NUM))

    def forward(self, images):
        return self.backbone(images)


def pool_study_logits(logits, study_index, count):
    """自编：参考报告的 Study 内 logit 算术平均，先聚合再 sigmoid。"""
    total = logits.new_zeros((count, CLASS_NUM))
    total.index_add_(0, study_index, logits)
    sizes = torch.bincount(study_index, minlength=count).clamp_min(1)
    return total / sizes[:, None]


def mean_member_probabilities(probabilities):
    """自编：三成员 sigmoid 概率等权平均，使用 float64 累加。"""
    if not probabilities:
        raise ValueError("至少需要一个模型概率")
    return torch.stack([values.double() for values in probabilities]).mean(0)


class StudyDataset(Dataset):
    """自编：Study 级十标签样本；训练最多两视图，验证/预测保留全部视图。"""

    def __init__(self, groups, train=False, size=384):
        self.groups, self.train, self.size = list(groups), bool(train), int(size)
        transforms = []
        if self.train:
            transforms = [RandomAffine(7, translate=(0.02, 0.02), scale=(0.95, 1.05)),
                          ColorJitter(brightness=0.1, contrast=0.1)]
        self.transform = Compose(transforms + [ToTensor(), Normalize((0.485, 0.456, 0.406),
                                                                       (0.229, 0.224, 0.225))])
        if not self.groups:
            raise ValueError("StudyDataset 不能为空")

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        """自编：相同 Study 的所有图保持同一标签；训练随机取最多两张。"""
        group = self.groups[index]
        views = group["views"]
        if self.train and len(views) > 2:
            chosen = torch.randperm(len(views))[:2].tolist()
            views = [views[position] for position in chosen]
            views.sort(key=lambda item: (item["view"], item["dicom"]))
        images = torch.stack([self.transform(read_image(item["path"], self.size)) for item in views])
        target = group["labels"]
        return (images, None if target is None else torch.as_tensor(target, dtype=torch.float32),
                tuple(item["view"] for item in views), group["subject"], group["study"])


def collate_studies(batch):
    """自编：不同 Study 的视图数可不同，拼接后记录每张图所属 Study。"""
    images, targets, signatures, subjects, studies, indices = [], [], [], [], [], []
    for position, (views, target, signature, subject, study) in enumerate(batch):
        images.append(views)
        if target is not None:
            targets.append(target)
        signatures.append(signature)
        subjects.append(subject)
        studies.append(study)
        indices.extend([position] * len(views))
    return (torch.cat(images), None if not targets else torch.stack(targets),
            torch.tensor(indices, dtype=torch.long), signatures, subjects, studies)


if __name__ == "__main__":
    network = create_model(pretrained=False)
    print(network)
    print("模型参数量:", sum(value.numel() for value in network.parameters()))
