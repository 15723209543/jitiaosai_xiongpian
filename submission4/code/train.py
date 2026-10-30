import csv
import hashlib
import json
import math
import re
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import ImageDataset, ImageModel
from predict import evaluate_models, load_predictor, validate_dual_checkpoint
from utils import (
    ARCHITECTURE, AUGMENT, BATCH_SIZE, CONFIG_PATH, DATA_ROOT, DROPOUT,
    EPOCHS, EXPERIMENT_NAME, GRADIENT_CLIP_NORM, SAMPLE_FRACTION, SAMPLE_MODE, SAMPLE_SEED,
    IMAGE_SIZE, LEARNING_RATE, LOSS, GPU_MEMORY_FRACTION, MIN_FREE_GPU_MB,
    MODEL_PATH, NUM_WORKERS, NUM_THREADS, RECORD_DIR, SECOND_ARCHITECTURE,
    SECOND_LEARNING_RATE, SECOND_FEATURE_LEARNING_RATE, SEED, STEM, THRESHOLD, USE_AMP, WEIGHT_DECAY,
    PRETRAIN_PATH, PRETRAIN_SHA256, PRETRAIN_URL,
    FIRST_INIT, RESNET_PRETRAIN_PATH, RESNET_PRETRAIN_SHA256, RESNET_PRETRAIN_URL,
    FIRST_FEATURE_LEARNING_RATE, FIRST_HEAD_LEARNING_RATE,
    DENSENET_PRETRAIN_PATH, DENSENET_PRETRAIN_SHA256, DENSENET_PRETRAIN_URL,
)
from utils import AsymmetricLoss, CLASS_NUM, ProgressReporter, TrainingLogger, calculate_metrics, is_lfs_pointer, class_balanced_positive_weights, load_records

LABEL_NAMES = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation",
    "Pneumonia", "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity",
    "Pleural Effusion", "No Finding",
]
CATEGORY_IDS = list(range(1, CLASS_NUM + 1))

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def create_sampled_datasets(train_csv, valid_csv, train_image_dir, valid_image_dir,
                            image_size=IMAGE_SIZE, augment=AUGMENT,
                            fraction=SAMPLE_FRACTION, mode=SAMPLE_MODE, seed=SAMPLE_SEED):
    """从 train＋valid 按 Study 抽样；支持独立抽样或互斥留出。"""
    if mode not in {"independent", "holdout"} or not 0 < fraction <= 1 or (mode == "holdout" and fraction >= 1):
        raise ValueError("抽样模式或比例无效。")
    records = (load_records(train_csv, train_image_dir, labeled=True) +
               load_records(valid_csv, valid_image_dir, labeled=True))
    dicom_ids, study_owners, study_labels, groups = set(), {}, {}, {}
    for record in records:
        dicom_id = record["dicom_id"]
        if dicom_id in dicom_ids:
            raise ValueError("train＋valid 存在重复 Dicom_id: %s" % dicom_id)
        dicom_ids.add(dicom_id)
        study_id = record["study_id"]
        subject_id = record["subject_id"]
        if study_id in study_owners and study_owners[study_id] != subject_id:
            raise ValueError("同一 Study_id 对应多个 Subject_id: %s" % study_id)
        study_owners[study_id] = subject_id
        study_key = (subject_id, study_id)
        if study_key in study_labels and not np.array_equal(study_labels[study_key], record["labels"]):
            raise ValueError("train＋valid 的同一 Study 标签不一致: %s/%s" % study_key)
        study_labels[study_key] = record["labels"]
        groups.setdefault(study_key, []).append(record)
    keys = list(groups)
    count = max(1, round(len(keys) * fraction))
    if mode == "holdout" and count >= len(keys):
        raise ValueError("留出模式没有评估 Study；请降低抽样比例。")
    rng = random.Random(seed)
    train_keys = set(rng.sample(keys, count))
    eval_keys = (set(rng.sample(keys, count)) if mode == "independent"
                 else set(keys) - train_keys)
    train_records = [r for r in records if (r["subject_id"], r["study_id"]) in train_keys]
    eval_records = [r for r in records if (r["subject_id"], r["study_id"]) in eval_keys]
    if len(train_records) < 2 or not eval_records:
        raise ValueError("抽样后的训练或评估图片不足。")
    training = ImageDataset(train_records, image_size, labeled=True, augment=augment)
    evaluation = ImageDataset(eval_records, image_size, labeled=True, augment=False)
    training.sample_info = evaluation.sample_info = {
        "mode": mode, "fraction": fraction, "seed": seed,
        "all_studies": len(keys), "train_studies": len(train_keys),
        "eval_studies": len(eval_keys), "overlap_studies": len(train_keys & eval_keys),
    }
    return training, evaluation


def fixed_blend_metrics(studies, names, blend_weight, threshold=THRESHOLD):
    """只用训练前固定的融合系数报告抽样评估指标。"""
    probabilities = (blend_weight * studies["probabilities"][names[0]] +
                     (1 - blend_weight) * studies["probabilities"][names[1]])
    return calculate_metrics(studies["labels"], probabilities, threshold)


def calculate_pos_weight(train_dataset, device=None):
    """来源：单模型训练代码复用；用全部训练图片的多标签频次计算 BCE 正类权重。"""
    labels = torch.stack([torch.as_tensor(r["labels"], dtype=torch.float32) for r in train_dataset.records])
    if labels.ndim != 2 or labels.shape[1] != CLASS_NUM or not torch.isin(labels, torch.tensor([0., 1.])).all():
        raise ValueError("训练标签必须为十维0/1向量。")
    positive = labels.sum(0)
    negative = len(labels) - positive
    if (positive <= 0).any() or (negative <= 0).any():
        raise ValueError("加权 BCE 要求训练集每个类别均含正负样本。")
    return torch.sqrt(negative / positive).to(DEVICE if device is None else device)


def save_final_checkpoint(states, config_data, model_path=MODEL_PATH, config_path=CONFIG_PATH):
    """原子保存预定最后一轮的两模型状态，不依据同集 AUC 选取轮次。"""
    model_path, config_path = Path(model_path), Path(config_path)
    checkpoint = {"models": states, "blend_weight": float(config_data["blend_weight"]), "format_version": 2}
    validate_dual_checkpoint(checkpoint)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    model_temp_path = model_path.with_name(model_path.name + '.tmp')
    config_temp_path = config_path.with_name(config_path.name + '.tmp')
    model_backup_path = model_path.with_name(model_path.name + '.backup')
    config_backup_path = config_path.with_name(config_path.name + '.backup')
    try:
        torch.save(checkpoint, model_temp_path)
        with config_temp_path.open('w', encoding='utf-8') as file:
            json.dump(config_data, file, ensure_ascii=False, indent=2)
        try:
            saved_state = torch.load(model_temp_path, map_location='cpu', weights_only=True)
        except TypeError:
            saved_state = torch.load(model_temp_path, map_location='cpu')
        validate_dual_checkpoint(saved_state)
        if {name: set(state) for name, state in saved_state['models'].items()} != {name: set(state) for name, state in states.items()}:
            raise RuntimeError('临时双模型参数不完整，保留原有最佳参数。')
        if model_backup_path.exists() or config_backup_path.exists():
            raise RuntimeError('发现上次未清理的模型备份文件，请先检查当前实验模型目录。')
        model_backed_up = config_backed_up = False
        model_installed = config_installed = False
        try:
            if model_path.is_file():
                model_path.replace(model_backup_path)
                model_backed_up = True
            if config_path.is_file():
                config_path.replace(config_backup_path)
                config_backed_up = True
            model_temp_path.replace(model_path)
            model_installed = True
            config_temp_path.replace(config_path)
            config_installed = True
        except Exception:
            if model_installed:
                model_path.unlink(missing_ok=True)
            if config_installed:
                config_path.unlink(missing_ok=True)
            if model_backed_up:
                model_backup_path.replace(model_path)
            if config_backed_up:
                config_backup_path.replace(config_path)
            raise
        else:
            model_backup_path.unlink(missing_ok=True)
            config_backup_path.unlink(missing_ok=True)
    finally:
        model_temp_path.unlink(missing_ok=True)
        config_temp_path.unlink(missing_ok=True)


def calculate_file_sha256(path):
    """来源：本项目自行编写；分块读取权重计算 SHA-256，兼容没有 file_digest 的 Python。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_public_pretrain(model, path=PRETRAIN_PATH, expected_sha256=PRETRAIN_SHA256, output=print):
    """来源：本项目自行编写；验证官方 ImageNet 权重哈希，仅初始化 EfficientNet 特征层。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("缺少合规预训练权重: %s" % path)
    actual_sha256 = calculate_file_sha256(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError("预训练权重 SHA-256 不符: %s" % path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("预训练权重必须是 PyTorch 状态字典。")
    features = {name: value for name, value in state.items()
                if not name.startswith("classifier.1.")}
    missing, unexpected = model.backbone.load_state_dict(features, strict=False)
    if set(missing) != {"classifier.1.weight", "classifier.1.bias"} or unexpected:
        raise ValueError("预训练骨干网络的参数名称与当前 torchvision 版本不匹配。")
    output("模型 B 已校验并载入 ImageNet-1K 公开权重: %s，SHA-256=%s" %
           (path, actual_sha256))
    return actual_sha256


def load_public_resnet(model, path=RESNET_PRETRAIN_PATH,
                       expected_sha256=RESNET_PRETRAIN_SHA256, output=print):
    """来源：复用上方公开权重的 SHA-256 核验思路；只迁移 ImageNet ResNet18 特征层。"""
    path = Path(path)
    if not path.is_file() or is_lfs_pointer(path):
        raise FileNotFoundError("缺少实际的 ImageNet ResNet18 权重: %s" % path)
    actual_sha256 = calculate_file_sha256(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError("ResNet18 预训练权重 SHA-256 不符: %s" % path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    features = {name: value for name, value in state.items() if not name.startswith("fc.")}
    missing, unexpected = model.backbone.load_state_dict(features, strict=False)
    if set(missing) != {"fc.1.weight", "fc.1.bias"} or unexpected:
        raise ValueError("ResNet18 预训练参数名称与当前结构不匹配。")
    output("模型 A 已校验并载入 ImageNet-1K 公开权重: %s，SHA-256=%s" %
           (path, actual_sha256))
    return actual_sha256


def load_public_densenet(model, path=DENSENET_PRETRAIN_PATH,
                         expected_sha256=DENSENET_PRETRAIN_SHA256, output=print):
    """来源：官方 DenseNet121 ImageNet 权重；复用公开权重哈希校验，仅迁移卷积特征层。"""
    path = Path(path)
    if not path.is_file() or is_lfs_pointer(path):
        raise FileNotFoundError("缺少实际的 ImageNet DenseNet121 权重: %s" % path)
    actual_sha256 = calculate_file_sha256(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError("DenseNet121 预训练权重 SHA-256 不符: %s" % path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    # 官方旧版 DenseNet 权重用 norm.1 / conv.2，torchvision 当前模型用 norm1 / conv2。
    old_key = re.compile(r"(denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))")
    features = {old_key.sub(r"\1\2", name): value for name, value in state.items()
                if not name.startswith("classifier.")}
    missing, unexpected = model.backbone.load_state_dict(features, strict=False)
    if set(missing) != {"classifier.1.weight", "classifier.1.bias"} or unexpected:
        raise ValueError("DenseNet121 预训练参数名称与当前结构不匹配。")
    output("模型 A 已校验并载入 DenseNet121 ImageNet 权重: %s，SHA-256=%s" %
           (path, actual_sha256))
    return actual_sha256


def create_first_optimizer(model, feature_lr=FIRST_FEATURE_LEARNING_RATE,
                           head_lr=FIRST_HEAD_LEARNING_RATE, weight_decay=WEIGHT_DECAY):
    """来源：复用 EfficientNet 分层学习率；DenseNet/ResNet 特征层慢更新，十类头快更新。"""
    head_name = "classifier" if model.architecture == "densenet121" else "fc"
    head = getattr(model.backbone, head_name)
    return optim.AdamW([
        {"params": (parameter for name, parameter in model.backbone.named_parameters()
                    if not name.startswith(head_name + ".")), "lr": feature_lr},
        {"params": head.parameters(), "lr": head_lr},
    ], weight_decay=weight_decay)


def create_second_optimizer(model, feature_lr=SECOND_FEATURE_LEARNING_RATE,
                            head_lr=SECOND_LEARNING_RATE, weight_decay=WEIGHT_DECAY):
    """来源：本项目自行编写；预训练特征层用小学习率，新十标签分类头用较大学习率。"""
    return optim.AdamW([
        {"params": model.backbone.features.parameters(), "lr": feature_lr},
        {"params": model.backbone.classifier.parameters(), "lr": head_lr},
    ], weight_decay=weight_decay)


class NoSingletonBatchSampler:
    """来源：本项目自行编写；随机遍历全部图片，拆开单张末批以兼容 BatchNorm。"""

    def __init__(self, image_count, batch_size, seed):
        if image_count < 2 or batch_size < 2:
            raise ValueError("至少需要两张训练图片且批量至少为2。")
        self.image_count = image_count
        self.batch_size = min(image_count, batch_size)
        if self.batch_size == 2 and image_count % 2:
            raise ValueError("奇数张训练图片无法用最大 batch=2 避免单张末批；请把 batch 设为至少3。")
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        indices = torch.randperm(self.image_count, generator=self.generator).tolist()
        regular_end = self.image_count
        if self.image_count % self.batch_size == 1:
            regular_end -= self.batch_size + 1
        for start in range(0, regular_end, self.batch_size):
            yield indices[start:start + self.batch_size]
        if regular_end != self.image_count:
            tail = indices[regular_end:]
            yield tail[:-2]
            yield tail[-2:]

    def __len__(self):
        return (self.image_count + self.batch_size - 1) // self.batch_size


def read_existing_dual_score(model_path, config_path, image_size):
    """重训前校验已有双模型，并读取配置里记录的历史 AUROC。"""
    model_path, config_path = Path(model_path), Path(config_path)
    if not model_path.exists() and not config_path.exists():
        return -float("inf")
    if not model_path.is_file() or not config_path.is_file():
        raise ValueError("已有双模型参数与配置不完整；拒绝覆盖，请先检查文件。")
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    if (config.get("architectures") not in (["resnet18", SECOND_ARCHITECTURE],
                                            ["densenet121", SECOND_ARCHITECTURE]) or
            config.get("image_size") != image_size or
            config.get("checkpoint_file") != model_path.name):
        raise ValueError("已有双模型配置与当前实验不匹配；拒绝覆盖。")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    weight = validate_dual_checkpoint(checkpoint)
    if set(checkpoint["models"]) != set(config["architectures"]):
        raise ValueError("已有双模型参数与配置的网络名称不一致；拒绝覆盖。")
    if abs(weight - float(config.get("blend_weight", -1))) > 1e-6:
        raise ValueError("已有双模型权重与配置不匹配；拒绝覆盖。")
    score = float(config.get("final_joint_macro_auc", config.get("best_macro_auc", float("nan"))))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("已有双模型记录的 AUROC 无效；拒绝覆盖。")
    return score


def prepare_dual_models(model_path=MODEL_PATH, config_path=CONFIG_PATH):
    """来源：原双模型恢复流程；修改为新 DenseNet 候选与旧最佳 EfficientNet 配对。"""
    model_path, config_path = Path(model_path), Path(config_path)
    if model_path.is_file() != config_path.is_file():
        raise FileNotFoundError("双模型参数与配置不完整，拒绝重训覆盖。")
    if model_path.is_file():
        if is_lfs_pointer(model_path):
            raise FileNotFoundError("双模型文件仍是 Git LFS 指针：%s" % model_path)
        predictor = load_predictor(model_path=model_path, config_path=config_path,
                                   device=torch.device("cpu"))
        config = predictor["config"]
        if config.get("image_size") != IMAGE_SIZE:
            raise ValueError("已有双模型输入尺寸与当前设置不一致。")
        models = predictor["models"]
        if FIRST_INIT == "resume":
            if set(models) != {ARCHITECTURE, SECOND_ARCHITECTURE}:
                raise ValueError("当前 PTH 不是 %s 双模型；请先用 ImageNet 初始化试训。" % ARCHITECTURE)
            return models, "已有同架构双模型最佳权重", config.get("pretrain_sha256")
        first = ImageModel(CLASS_NUM, DROPOUT, ARCHITECTURE, STEM,
                           input_normalization="imagenet")
        if ARCHITECTURE == "densenet121":
            load_public_densenet(first)
        else:
            load_public_resnet(first)
        return {ARCHITECTURE: first, SECOND_ARCHITECTURE: models[SECOND_ARCHITECTURE]}, \
            "ImageNet-1K 公开自然图像权重", config.get("pretrain_sha256")
    if FIRST_INIT == "resume":
        raise FileNotFoundError("没有同架构双模型 PTH，不能使用 CXR_FIRST_INIT=resume。")
    models = {
        ARCHITECTURE: ImageModel(CLASS_NUM, DROPOUT, ARCHITECTURE, STEM,
                                 input_normalization="imagenet"),
        SECOND_ARCHITECTURE: ImageModel(CLASS_NUM, DROPOUT, SECOND_ARCHITECTURE, "standard"),
    }
    if ARCHITECTURE == "densenet121":
        load_public_densenet(models[ARCHITECTURE])
    else:
        load_public_resnet(models[ARCHITECTURE])
    digest = load_public_pretrain(models[SECOND_ARCHITECTURE])
    return models, "ImageNet-1K 公开自然图像权重", digest


def train(train_dataset, valid_dataset, output_dim=CLASS_NUM):
    """两个模型在抽样 Study 上训练，并在另一次抽样的无增强视图上评估。"""
    torch.set_num_threads(NUM_THREADS)
    sample_info = train_dataset.sample_info
    print("本次训练划分: 模式=%s, 比例=%.1f%%, 种子=%d | Study 全集=%d, 训练=%d, 评估=%d, 重叠=%d | 图片 训练=%d, 评估=%d" %
          (sample_info["mode"], 100 * sample_info["fraction"], sample_info["seed"],
           sample_info["all_studies"], sample_info["train_studies"],
           sample_info["eval_studies"], sample_info["overlap_studies"],
           len(train_dataset), len(valid_dataset)))
    print("数据目录:", DATA_ROOT)
    print("输入张量: [batch, 3, %d, %d] | CPU线程=%d | 数据读取进程=%d" %
          (IMAGE_SIZE, IMAGE_SIZE, NUM_THREADS, NUM_WORKERS))
    if DEVICE.type == "cuda":
        if MIN_FREE_GPU_MB:
            free_mb = torch.cuda.mem_get_info(DEVICE)[0] / 1024 ** 2
            print("启动前空闲 CUDA 显存: %.0f MiB；最低要求: %d MiB" % (free_mb, MIN_FREE_GPU_MB))
            if free_mb < MIN_FREE_GPU_MB:
                raise RuntimeError("GPU 空闲显存不足，未启动训练，以免影响其他任务。")
        if GPU_MEMORY_FRACTION is not None:
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, DEVICE)
            print("本进程 CUDA 显存分配上限: %.1f%%" % (100 * GPU_MEMORY_FRACTION))
        print("=" * 50)
        print("GPU训练已启用:", torch.cuda.get_device_name(0))
        print("PyTorch版本:", torch.__version__)
        print("CUDA版本:", torch.version.cuda)
        print("GPU显存: %.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 1024 ** 3))
        print("=" * 50)
        torch.backends.cudnn.benchmark = True
    else:
        print("当前使用CPU训练；双模型将较慢，建议使用GPU。")
        print("PyTorch版本:", torch.__version__)
        print("CUDA是否可用:", torch.cuda.is_available())

    if output_dim != CLASS_NUM or EPOCHS <= 0 or LOSS not in {"bce", "weighted_bce", "asymmetric", "cb_asymmetric"}:
        raise ValueError("要求十类输出、正训练轮数及 bce/weighted_bce/asymmetric/cb_asymmetric 损失。")
    if train_dataset.image_size != IMAGE_SIZE or valid_dataset.image_size != IMAGE_SIZE:
        raise ValueError("数据集尺寸与当前实验 IMAGE_SIZE 不一致。")
    if valid_dataset.augment:
        raise ValueError("抽样评估视图不能启用随机增强。")
    if len(train_dataset) < 2 or len(valid_dataset) < 1:
        raise ValueError("抽样后训练或评估图片不足。")
    torch.manual_seed(SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    batch_sampler = NoSingletonBatchSampler(len(train_dataset), BATCH_SIZE, SEED)
    train_batch_size = batch_sampler.batch_size
    dataloader = DataLoader(
        train_dataset, batch_sampler=batch_sampler, num_workers=NUM_WORKERS,
        persistent_workers=NUM_WORKERS > 0, pin_memory=DEVICE.type == "cuda",
    )
    names = (ARCHITECTURE, SECOND_ARCHITECTURE)
    models, first_initialization, pretrain_sha256 = prepare_dual_models()
    first_learning_rate = LEARNING_RATE
    for model in models.values():
        model.to(DEVICE)
    pos_weight = (calculate_pos_weight(train_dataset) if LOSS == "weighted_bce" else
                  class_balanced_positive_weights(train_dataset.records) if LOSS == "cb_asymmetric" else None)
    criterion = (AsymmetricLoss(pos_weight=pos_weight) if LOSS in {"asymmetric", "cb_asymmetric"} else
                 nn.BCEWithLogitsLoss(pos_weight=pos_weight))
    criterion.to(DEVICE)
    initial_lrs = {SECOND_ARCHITECTURE: SECOND_LEARNING_RATE,
                   "efficientnet_b0_features": SECOND_FEATURE_LEARNING_RATE}
    if FIRST_INIT == "imagenet":
        initial_lrs[ARCHITECTURE + "_features"] = FIRST_FEATURE_LEARNING_RATE
        initial_lrs[ARCHITECTURE + "_head"] = FIRST_HEAD_LEARNING_RATE
    else:
        initial_lrs[ARCHITECTURE] = first_learning_rate
    optimizers = {
        ARCHITECTURE: create_first_optimizer(models[ARCHITECTURE]) if FIRST_INIT == "imagenet" else
                      optim.AdamW(models[ARCHITECTURE].parameters(), lr=first_learning_rate,
                                  weight_decay=WEIGHT_DECAY),
        SECOND_ARCHITECTURE: create_second_optimizer(models[SECOND_ARCHITECTURE]),
    }
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scalers = {name: torch.amp.GradScaler("cuda", enabled=amp_enabled) for name in names}
    logger = TrainingLogger(RECORD_DIR)
    history_path = logger.path.with_suffix(".csv")
    logger.write("实验: %s | 输入=%d, device=%s, 抽样训练图片=%d, 抽样评估图片=%d" %
                 (EXPERIMENT_NAME, IMAGE_SIZE, DEVICE, len(train_dataset), len(valid_dataset)))
    logger.write("Study抽样: 模式=%s, 比例=%.3f, 种子=%d, 全集=%d, 训练=%d, 评估=%d, 重叠=%d" %
                 (sample_info["mode"], sample_info["fraction"], sample_info["seed"],
                  sample_info["all_studies"], sample_info["train_studies"],
                  sample_info["eval_studies"], sample_info["overlap_studies"]))
    logger.write("抽样评估 AUC 仅供观察，不代表独立验证或官网测试成绩。")
    logger.write("规则第3条：抽样评估 AUC 只观察；轮数、学习率和融合系数预先固定，不早停、不按 AUC 选 checkpoint。")
    logger.write("两个模型独立训练，共用同一批全部训练图片；模型 A=%s，初始化=%s；模型 B=EfficientNet-B0。" %
                 (ARCHITECTURE, first_initialization))
    logger.write("模型 B 公开权重: %s | SHA-256: %s" % (PRETRAIN_URL, pretrain_sha256))
    first_url, first_hash = ((DENSENET_PRETRAIN_URL, DENSENET_PRETRAIN_SHA256)
                             if ARCHITECTURE == "densenet121" else
                             (RESNET_PRETRAIN_URL, RESNET_PRETRAIN_SHA256))
    if FIRST_INIT == "resume" and CONFIG_PATH.is_file():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            previous_config = json.load(file)
        first_url = previous_config.get("first_pretrain_url", previous_config.get("resnet_pretrain_url"))
        first_hash = previous_config.get("first_pretrain_sha256", previous_config.get("resnet_pretrain_sha256"))
    if FIRST_INIT == "imagenet":
        logger.write("模型 A 公开权重: %s | SHA-256: %s；预先指定初始化方式。" %
                     (first_url, first_hash))
    logger.write("AdamW | 学习率=%s, batch=%d, dropout=%g, loss=%s, augment=%s, AMP=%s" %
                 (initial_lrs, train_batch_size, DROPOUT, LOSS,
                  train_dataset.augment, amp_enabled))
    if train_batch_size != BATCH_SIZE:
        logger.write("训练批量由 %d 调整为 %d；全部 %d 张图片仍会参与训练。" %
                     (BATCH_SIZE, train_batch_size, len(train_dataset)))
    if len(train_dataset) % train_batch_size == 1:
        logger.write("最后 %d 张训练图片分为 %d 张和 2 张，避免单张末批；不丢图片。" %
                     (train_batch_size + 1, train_batch_size - 1))
    logger.write("训练 loss 为%s；抽样评估 loss 为普通 BCE。" % LOSS)
    if pos_weight is not None:
        logger.write("pos_weight: %s%s" % (pos_weight.tolist(),
                     " (CVPR 2019 effective number, Study 级计数, beta=0.9995)" if LOSS == "cb_asymmetric" else ""))
    for name in names:
        logger.write("%s 参数量: %d" % (name, sum(p.numel() for p in models[name].parameters())))
    logger.write("指标记录: %s" % history_path)
    logger.write("本次训练固定运行 %d 轮，仅保存最后一轮；模型 A 按初始化选项加载，不继承旧轮次或优化器状态。" % EPOCHS)

    previous_config_auc = read_existing_dual_score(MODEL_PATH, CONFIG_PATH, IMAGE_SIZE)
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        previous_config = json.load(file)
    fixed_blend_weight = float(previous_config["blend_weight"])
    logger.write("训练前固定融合权重=%.2f；原配置 AUROC=%.8f（旧 valid 口径，仅供历史参考）。" %
                 (fixed_blend_weight, previous_config_auc))

    baseline_metrics, baseline_studies = evaluate_models(
        models, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write)
    for name in names:
        logger.write("epoch 0 | %s 抽样评估 loss=%.5f, acc=%.5f, auc=%.8f, f1=%.5f" %
                     (name, baseline_metrics[name]["loss"], baseline_metrics[name]["accuracy"],
                      baseline_metrics[name]["macro_auc"],
                      baseline_metrics[name]["macro_f1"]))
    baseline_combo = fixed_blend_metrics(baseline_studies, names, fixed_blend_weight)
    logger.write("epoch 0 | 固定权重双模型 acc=%.5f, auc=%.8f, f1=%.5f, 模型A权重=%.2f（仅监测）" %
                 (baseline_combo["accuracy"], baseline_combo["macro_auc"],
                  baseline_combo["macro_f1"], fixed_blend_weight))
    fields = ["epoch", "first_train_loss", "second_train_loss",
              "first_train_accuracy", "second_train_accuracy",
              "first_joint_loss", "second_joint_loss",
              "first_joint_accuracy", "second_joint_accuracy",
              "first_joint_auc", "second_joint_auc",
              "ensemble_accuracy", "ensemble_auc", "ensemble_f1", "first_blend_weight"]
    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        for model in models.values():
            model.train()
        total_loss = {name: 0.0 for name in names}
        total_correct = {name: 0 for name in names}
        total_samples = total_labels = 0
        reporter = ProgressReporter("训练 epoch %d/%d（图片）" % (epoch, EPOCHS),
                                    len(train_dataset), output=logger.write,
                                    initial_detail="A acc=待计算, B acc=待计算").start()
        try:
            for x, y, _subjects, _studies in dataloader:
                x = x.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                y = y.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                for name in names:
                    optimizers[name].zero_grad(set_to_none=True)
                    with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                        logits = models[name](x)
                        loss = criterion(logits, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError("%s 训练损失出现非有限值；旧单模型和既有双模型均保持不变。" % name)
                    scalers[name].scale(loss).backward()
                    scalers[name].unscale_(optimizers[name])
                    nn.utils.clip_grad_norm_(models[name].parameters(), GRADIENT_CLIP_NORM,
                                             error_if_nonfinite=not amp_enabled)
                    scalers[name].step(optimizers[name])
                    scalers[name].update()
                    total_loss[name] += loss.item() * len(y)
                    total_correct[name] += ((torch.sigmoid(logits.detach()) >= THRESHOLD) ==
                                            (y >= 0.5)).sum().item()
                total_samples += len(y)
                total_labels += y.numel()
                reporter.update(total_samples, "A loss=%.5f, acc=%.5f | B loss=%.5f, acc=%.5f（图片级累计）" %
                                (total_loss[names[0]] / total_samples,
                                 total_correct[names[0]] / total_labels,
                                 total_loss[names[1]] / total_samples,
                                 total_correct[names[1]] / total_labels))
        finally:
            reporter.stop()

        metrics, studies = evaluate_models(models, valid_dataset, BATCH_SIZE, DEVICE,
                                           THRESHOLD, logger.write)
        if (studies["study_ids"] != baseline_studies["study_ids"] or
                not np.array_equal(studies["labels"], baseline_studies["labels"])):
            raise ValueError("抽样评估 Study 或标签在训练期间发生变化，拒绝融合。")
        for name in names:
            score = metrics[name]["macro_auc"]
            logger.write("epoch %d | %s 抽样评估 acc=%.5f, auc=%.8f, f1=%.5f（不用于选模）" %
                         (epoch, name, metrics[name]["accuracy"], score, metrics[name]["macro_f1"]))
            logger.write("%s 各类 AUC: %s" % (name, metrics[name]["per_class_auc"]))

        combo = fixed_blend_metrics(studies, names, fixed_blend_weight)

        record = {
            "epoch": epoch, "first_train_loss": total_loss[names[0]] / total_samples,
            "second_train_loss": total_loss[names[1]] / total_samples,
            "first_train_accuracy": total_correct[names[0]] / total_labels,
            "second_train_accuracy": total_correct[names[1]] / total_labels,
            "first_joint_loss": metrics[names[0]]["loss"],
            "second_joint_loss": metrics[names[1]]["loss"],
            "first_joint_accuracy": metrics[names[0]]["accuracy"],
            "second_joint_accuracy": metrics[names[1]]["accuracy"],
            "first_joint_auc": metrics[names[0]]["macro_auc"],
            "second_joint_auc": metrics[names[1]]["macro_auc"],
            "ensemble_accuracy": combo["accuracy"],
            "ensemble_auc": combo["macro_auc"], "ensemble_f1": combo["macro_f1"],
            "first_blend_weight": fixed_blend_weight,
        }
        with history_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(record)
        logger.write("epoch %d/%d | A loss=%.5f, acc=%.5f | B loss=%.5f, acc=%.5f" %
                     (epoch, EPOCHS, record["first_train_loss"], record["first_train_accuracy"],
                      record["second_train_loss"], record["second_train_accuracy"]))
        logger.write("双模型 | 固定权重抽样评估 acc=%.5f, auc=%.8f, f1=%.5f, A权重=%.2f；本轮不选模、不保存 | %.1fs" %
                     (combo["accuracy"], combo["macro_auc"], combo["macro_f1"],
                      fixed_blend_weight, time.time() - started))
        logger.write("双模型各类 AUC: %s" % combo["per_class_auc"])
    if not math.isfinite(combo["macro_auc"]):
        raise RuntimeError("固定末轮的抽样评估 AUC 无效；拒绝写入不可核验的配置。")
    config = {
        "experiment_name": EXPERIMENT_NAME,
        "architectures": list(names), "stem": STEM,
        "pretrained": {ARCHITECTURE: first_initialization,
                       SECOND_ARCHITECTURE: "ImageNet-1K 公开自然图像权重"},
        "pretrain_url": PRETRAIN_URL, "pretrain_sha256": pretrain_sha256,
        "first_pretrain_url": first_url, "first_pretrain_sha256": first_hash,
        "input_normalization": {ARCHITECTURE: models[ARCHITECTURE].input_normalization,
                                SECOND_ARCHITECTURE: "imagenet"},
        "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
        "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE,
        "train_batch_size": train_batch_size,
        "num_workers": NUM_WORKERS, "num_threads": NUM_THREADS, "dropout": DROPOUT,
        "threshold": THRESHOLD, "aggregation": "mean",
        "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
        "checkpoint_file": MODEL_PATH.name, "blend_weight": fixed_blend_weight,
        "final_joint_macro_auc": combo["macro_auc"],
        "final_joint_macro_f1": combo["macro_f1"],
        "final_individual_joint_auc": {name: metrics[name]["macro_auc"] for name in names},
        "per_class_auc": combo["per_class_auc"],
        "optimizer": "AdamW", "learning_rates": initial_lrs,
        "weight_decay": WEIGHT_DECAY, "loss": LOSS,
        "pos_weight": None if pos_weight is None else pos_weight.tolist(),
        "augmentation": train_dataset.augment, "amp": amp_enabled,
        "gradient_clip_norm": GRADIENT_CLIP_NORM, "seed": SEED,
        "selection_metric": "fixed_final_epoch",
        "checkpoint_policy": "last_epoch_only_no_auc_selection",
        "fixed_epochs": EPOCHS,
        "evaluation_metric": "train_valid_study_macro_auc",
        "evaluation_dataset": "sampled_train+valid",
        "sample_mode": sample_info["mode"],
        "sample_fraction": sample_info["fraction"],
        "sample_seed": sample_info["seed"],
        "sample_study_counts": {key: sample_info[key] for key in
                                ("all_studies", "train_studies", "eval_studies", "overlap_studies")},
        "evaluation_in_sample": True,
        "baseline_joint_macro_auc": baseline_combo["macro_auc"],
        "previous_recorded_macro_auc": previous_config_auc,
        "previous_recorded_metric": previous_config.get("selection_metric"),
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    states = {name: {key: value.detach().cpu().clone()
                     for key, value in models[name].state_dict().items()} for name in names}
    save_final_checkpoint(states, config, MODEL_PATH, CONFIG_PATH)
    logger.write("训练完成 | 固定末轮=%d, 训练集内双模型 auc=%.8f, f1=%.5f；未按 AUC 选择轮次。" %
                 (EPOCHS, combo["macro_auc"], combo["macro_f1"]))
    logger.write("双模型参数: %s；预测 CSV 不自动更新。" % MODEL_PATH)
    return {
        "final_epoch": EPOCHS, "final_joint_macro_auc": combo["macro_auc"],
        "final_joint_macro_f1": combo["macro_f1"], "model_path": MODEL_PATH,
        "config_path": CONFIG_PATH, "record_path": logger.path, "history_path": history_path,
    }


if __name__ == "__main__":
    datasets = create_sampled_datasets(DATA_ROOT / "train.csv", DATA_ROOT / "valid.csv",
                                     DATA_ROOT / "train", DATA_ROOT / "valid", IMAGE_SIZE, augment=AUGMENT)
    train(*datasets)
