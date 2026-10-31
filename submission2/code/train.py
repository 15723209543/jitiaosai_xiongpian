import csv
import hashlib
import json
import math
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import ImageModel, create_dataset
from predict import evaluate_models, load_predictor, validate_dual_checkpoint
from utils import (
    ARCHITECTURE, AUGMENT, BATCH_SIZE, CONFIG_PATH, DATA_ROOT, DROPOUT,
    EARLY_STOPPING_PATIENCE, EPOCHS, EXPERIMENT_NAME, GRADIENT_CLIP_NORM,
    IMAGE_SIZE, LEARNING_RATE, LOSS, GPU_MEMORY_FRACTION, MIN_FREE_GPU_MB,
    MODEL_PATH, NUM_WORKERS, NUM_THREADS, RECORD_DIR, SECOND_ARCHITECTURE, SUBMISSION_DIR,
    SECOND_LEARNING_RATE, SECOND_FEATURE_LEARNING_RATE, SEED, STEM, THRESHOLD, USE_AMP, WEIGHT_DECAY,
    PRETRAIN_PATH, PRETRAIN_SHA256, PRETRAIN_URL,
    FIRST_INIT, RESNET_PRETRAIN_PATH, RESNET_PRETRAIN_SHA256, RESNET_PRETRAIN_URL,
    FIRST_FEATURE_LEARNING_RATE, FIRST_HEAD_LEARNING_RATE,
    DENSENET_PRETRAIN_PATH, DENSENET_PRETRAIN_SHA256, DENSENET_PRETRAIN_URL,
)
from utils import AsymmetricLoss, CLASS_NUM, ProgressReporter, TrainingLogger, choose_blend_weight, is_lfs_pointer, class_balanced_positive_weights, aggregate_study_probabilities, calculate_metrics

LABEL_NAMES = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation",
    "Pneumonia", "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity",
    "Pleural Effusion", "No Finding",
]
CATEGORY_IDS = list(range(1, CLASS_NUM + 1))
CANDIDATE_CONFIG_DIR = SUBMISSION_DIR.parent / '项目文档' / '训练记录' / 'submission2' / '候选配置'

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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


def save_best_checkpoint(states, config_data, model_path=MODEL_PATH, config_path=CONFIG_PATH):
    """来源：原单模型原子保存流程复用；改为在一个 PTH 中保存两个独立最佳状态。"""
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


def keep_individual_best(name, model, metrics, probabilities, epoch, best):
    """来源：原每轮验证后选最佳权重逻辑复用；两个模型分别复制各自最佳参数。"""
    score = float(metrics["macro_auc"])
    if not math.isfinite(score) or score <= best.get(name, {}).get("macro_auc", -float("inf")):
        return False
    best[name] = {
        "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "macro_auc": score,
        "metrics": metrics.copy(),
        "probabilities": np.asarray(probabilities, dtype=np.float32).copy(),
        "epoch": epoch,
    }
    return True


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


def batch_size_without_singleton(image_count, preferred_batch_size):
    """来源：本项目自行编写；不丢训练图片，同时避免 BatchNorm 收到单张末批。"""
    if image_count < 2 or preferred_batch_size < 2:
        raise ValueError("至少需要两张训练图片且批量至少为2。")
    for batch_size in range(min(image_count, preferred_batch_size), 1, -1):
        if image_count % batch_size != 1:
            return batch_size
    raise ValueError("无法把训练集划分为没有单张末批的批次。")


def should_save_ensemble(candidate_auc, baseline_auc, saved_auc):
    """来源：本项目自行编写；只有超过训练前基线及已有双模型成绩才覆盖参数。"""
    return (math.isfinite(candidate_auc) and candidate_auc > baseline_auc and
            candidate_auc > saved_auc)


def update_candidate_patience(candidate_auc, best_candidate_auc, no_improvement):
    """来源：本项目自行编写；新架构未追上旧模型前，也按自身验证 AUC 进步重置早停。"""
    if math.isfinite(candidate_auc) and candidate_auc > best_candidate_auc:
        return candidate_auc, 0
    return best_candidate_auc, no_improvement + 1


def read_existing_dual_score(model_path, config_path, image_size):
    """来源：本项目自行编写；重训前校验已有双模型，并读取其已记录的验证 AUROC。"""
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
    score = float(config.get("best_macro_auc", float("nan")))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("已有双模型验证 AUROC 无效；拒绝覆盖。")
    return score


def remove_old_round_metadata(config_path=CONFIG_PATH):
    """来源：本项目自行编写；续训时清除旧配置里的轮次与旧实验基线，不改模型权重。"""
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    old_fields = ("best_epoch", "best_individual_epochs", "max_epochs",
                  "baseline_individual_auc", "baseline_ensemble_auc", "previous_saved_ensemble_auc")
    if not any(field in config for field in old_fields):
        return
    for field in old_fields:
        config.pop(field, None)
    temp_path = config_path.with_name(config_path.name + ".round_cleanup.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(config, file, ensure_ascii=False, indent=2)
        temp_path.replace(config_path)
    finally:
        temp_path.unlink(missing_ok=True)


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
    """来源：单模型 DataLoader→前向→BCE→反传→验证循环复用；扩为两个独立模型。"""
    torch.set_num_threads(NUM_THREADS)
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
        raise ValueError("验证集不能启用随机增强。")
    torch.manual_seed(SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    train_batch_size = batch_size_without_singleton(len(train_dataset), BATCH_SIZE)
    dataloader = DataLoader(
        train_dataset, batch_size=train_batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED), num_workers=NUM_WORKERS,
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
    schedulers = {
        name: optim.lr_scheduler.ReduceLROnPlateau(
            optimizers[name], mode="max", factor=0.5, patience=2, min_lr=1e-6)
        for name in names
    }
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scalers = {name: torch.amp.GradScaler("cuda", enabled=amp_enabled) for name in names}
    logger = TrainingLogger(RECORD_DIR)
    history_path = logger.path.with_suffix(".csv")
    logger.write("实验: %s | 输入=%d, device=%s, 训练图片=%d, 验证图片=%d" %
                 (EXPERIMENT_NAME, IMAGE_SIZE, DEVICE, len(train_dataset), len(valid_dataset)))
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
        logger.write("模型 A 公开权重: %s | SHA-256: %s；已有双模型PTH只作比较基线，不会在训练前覆盖。" %
                     (first_url, first_hash))
    logger.write("AdamW | 学习率=%s, batch=%d, dropout=%g, loss=%s, augment=%s, AMP=%s" %
                 (initial_lrs, train_batch_size, DROPOUT, LOSS,
                  train_dataset.augment, amp_enabled))
    if train_batch_size != BATCH_SIZE:
        logger.write("训练批量由 %d 调整为 %d，仅避免单张末批；全部 %d 张图片仍会参与训练。" %
                     (BATCH_SIZE, train_batch_size, len(train_dataset)))
    logger.write("训练 loss 为%s；验证 loss 为普通 BCE。" % LOSS)
    if pos_weight is not None:
        logger.write("pos_weight: %s%s" % (pos_weight.tolist(),
                     " (CVPR 2019 effective number, Study 级计数, beta=0.9995)" if LOSS == "cb_asymmetric" else ""))
    for name in names:
        logger.write("%s 参数量: %d" % (name, sum(p.numel() for p in models[name].parameters())))
    logger.write("指标记录: %s" % history_path)
    logger.write("本次训练从 epoch 1 重新计数；模型 B 继承已评分最佳权重，模型 A 按初始化选项加载；不继承旧轮次或优化器状态。")

    baseline_metrics, baseline_studies = evaluate_models(
        models, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write)
    best = {}
    for name in names:
        if not keep_individual_best(
                name, models[name], baseline_metrics[name],
                baseline_studies["probabilities"][name], 0, best):
            raise RuntimeError("训练前 %s 验证 AUROC 无效，无法建立比较基线。" % name)
        logger.write("epoch 0 | %s 验证 loss=%.5f, acc=%.5f, auc=%.8f, f1=%.5f" %
                     (name, baseline_metrics[name]["loss"], baseline_metrics[name]["accuracy"],
                      baseline_metrics[name]["macro_auc"],
                      baseline_metrics[name]["macro_f1"]))
    baseline_weight, baseline_combo = choose_blend_weight(
        baseline_studies["labels"], best[names[0]]["probabilities"],
        best[names[1]]["probabilities"], THRESHOLD)
    logger.write("epoch 0 | 双模型融合 acc=%.5f, auc=%.8f, f1=%.5f, 模型A权重=%.1f（仅基线，不保存）" %
                 (baseline_combo["accuracy"], baseline_combo["macro_auc"],
                  baseline_combo["macro_f1"], baseline_weight))

    saved_before_training = read_existing_dual_score(MODEL_PATH, CONFIG_PATH, IMAGE_SIZE)
    if math.isfinite(saved_before_training):
        remove_old_round_metadata(CONFIG_PATH)
        logger.write("已有双模型参数的验证 AUROC=%.8f；新结果必须同时超过该值和 epoch 0 基线才覆盖。" %
                     saved_before_training)
    best_combo_auc, best_combo_epoch, best_combo_metrics = saved_before_training, None, None
    best_candidate_auc = baseline_combo["macro_auc"]
    no_improvement = 0
    fields = ["epoch", "first_train_loss", "second_train_loss",
              "first_train_accuracy", "second_train_accuracy",
              "first_valid_loss", "second_valid_loss",
              "first_valid_accuracy", "second_valid_accuracy",
              "first_valid_auc", "second_valid_auc",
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
            raise ValueError("验证集 Study 或标签在训练期间发生变化，拒绝融合。")
        individual_improved = {}
        for name in names:
            previous = best[name]["macro_auc"]
            score = metrics[name]["macro_auc"]
            if math.isfinite(score):
                schedulers[name].step(score)
            updated = keep_individual_best(name, models[name], metrics[name],
                                           studies["probabilities"][name], epoch, best)
            individual_improved[name] = updated
            logger.write("epoch %d | %s 本轮 acc=%.5f, auc=%.8f, 上次最佳 auc=%.8f, 本轮 f1=%.5f，%s" %
                         (epoch, name, metrics[name]["accuracy"], score, previous, metrics[name]["macro_f1"],
                          "更新该模型参数" if updated else "保留该模型最佳参数"))
            logger.write("%s 各类 AUC: %s" % (name, metrics[name]["per_class_auc"]))

        blend_weight, combo = choose_blend_weight(
            studies["labels"], best[names[0]]["probabilities"],
            best[names[1]]["probabilities"], THRESHOLD)
        previous_combo = max(best_combo_auc, baseline_combo["macro_auc"])
        improved_combo = should_save_ensemble(
            combo["macro_auc"], baseline_combo["macro_auc"], best_combo_auc)
        best_candidate_auc, no_improvement = update_candidate_patience(
            combo["macro_auc"], best_candidate_auc, no_improvement)
        if individual_improved[names[0]]:
            no_improvement = 0
        if improved_combo:
            config = {
                "experiment_name": EXPERIMENT_NAME,
                "architectures": list(names), "stem": STEM,
                "pretrained": {ARCHITECTURE: first_initialization,
                               SECOND_ARCHITECTURE: "ImageNet-1K 公开自然图像权重"},
                "pretrain_url": PRETRAIN_URL, "pretrain_sha256": pretrain_sha256,
                "first_pretrain_url": first_url,
                "first_pretrain_sha256": first_hash,
                "input_normalization": {ARCHITECTURE: models[ARCHITECTURE].input_normalization,
                                        SECOND_ARCHITECTURE: "imagenet"},
                "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
                "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE,
                "train_batch_size": train_batch_size,
                "num_workers": NUM_WORKERS, "num_threads": NUM_THREADS, "dropout": DROPOUT,
                "threshold": THRESHOLD, "aggregation": "mean",
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                "checkpoint_file": MODEL_PATH.name, "blend_weight": blend_weight,
                "best_macro_auc": combo["macro_auc"],
                "best_macro_f1": combo["macro_f1"],
                "best_individual_auc": {name: best[name]["macro_auc"] for name in names},
                "per_class_auc": combo["per_class_auc"],
                "optimizer": "AdamW", "learning_rates": initial_lrs,
                "weight_decay": WEIGHT_DECAY, "loss": LOSS,
                "pos_weight": None if pos_weight is None else pos_weight.tolist(),
                "augmentation": train_dataset.augment, "amp": amp_enabled,
                "gradient_clip_norm": GRADIENT_CLIP_NORM, "seed": SEED,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "selection_metric": "study_macro_auc",
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            save_best_checkpoint({name: best[name]["state"] for name in names}, config,
                                 MODEL_PATH, CONFIG_PATH)
            best_combo_auc, best_combo_epoch, best_combo_metrics = combo["macro_auc"], epoch, combo

        record = {
            "epoch": epoch, "first_train_loss": total_loss[names[0]] / total_samples,
            "second_train_loss": total_loss[names[1]] / total_samples,
            "first_train_accuracy": total_correct[names[0]] / total_labels,
            "second_train_accuracy": total_correct[names[1]] / total_labels,
            "first_valid_loss": metrics[names[0]]["loss"],
            "second_valid_loss": metrics[names[1]]["loss"],
            "first_valid_accuracy": metrics[names[0]]["accuracy"],
            "second_valid_accuracy": metrics[names[1]]["accuracy"],
            "first_valid_auc": metrics[names[0]]["macro_auc"],
            "second_valid_auc": metrics[names[1]]["macro_auc"],
            "ensemble_accuracy": combo["accuracy"],
            "ensemble_auc": combo["macro_auc"], "ensemble_f1": combo["macro_f1"],
            "first_blend_weight": blend_weight,
        }
        with history_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(record)
        logger.write("epoch %d/%d | A loss=%.5f, acc=%.5f | B loss=%.5f, acc=%.5f" %
                     (epoch, EPOCHS, record["first_train_loss"], record["first_train_accuracy"],
                      record["second_train_loss"], record["second_train_accuracy"]))
        logger.write("双模型 | 本轮最佳权重融合 acc=%.5f, auc=%.8f, 上次已保存 auc=%s, f1=%.5f, A权重=%.1f，%s | %.1fs" %
                     (combo["accuracy"], combo["macro_auc"],
                      "无" if not math.isfinite(previous_combo) else "%.8f" % previous_combo,
                      combo["macro_f1"], blend_weight,
                      "已更新双模型PTH" if improved_combo else "保留原双模型PTH",
                      time.time() - started))
        logger.write("早停依据 | 本次候选最佳融合 auc=%.8f，模型A最佳 auc=%.8f，连续无进步=%d/%d" %
                     (best_candidate_auc, best[names[0]]["macro_auc"],
                      no_improvement, EARLY_STOPPING_PATIENCE))
        logger.write("双模型各类 AUC: %s" % combo["per_class_auc"])
        if no_improvement >= EARLY_STOPPING_PATIENCE:
            logger.write("候选融合及模型A验证 AUC 连续%d轮未提高，提前停止。" % no_improvement)
            break

    if best_combo_metrics is None:
        if math.isfinite(saved_before_training):
            with CONFIG_PATH.open("r", encoding="utf-8") as file:
                previous_config = json.load(file)
            logger.write("本次训练未超过基线或已有双模型 AUROC；保留既有双模型参数，不覆盖。")
            return {
                "best_epoch": None,
                "best_macro_auc": saved_before_training,
                "best_macro_f1": previous_config.get("best_macro_f1"),
                "model_path": MODEL_PATH, "config_path": CONFIG_PATH,
                "record_path": logger.path, "history_path": history_path,
            }
        raise RuntimeError("本次训练未超过训练前融合基线，未生成双模型参数；旧单模型保持不变。")
    logger.write("训练完成 | 最佳轮=%d, 双模型 auc=%.8f, f1=%.5f" %
                 (best_combo_epoch, best_combo_auc, best_combo_metrics["macro_f1"]))
    logger.write("双模型参数: %s；旧版单模型参数保持不变。" % MODEL_PATH)
    return {
        "best_epoch": best_combo_epoch, "best_macro_auc": best_combo_auc,
        "best_macro_f1": best_combo_metrics["macro_f1"], "model_path": MODEL_PATH,
        "config_path": CONFIG_PATH, "record_path": logger.path, "history_path": history_path,
    }


def evaluate_candidate(model, dataset, batch_size, device):
    """在原始独立 valid Study 上计算与现有 submission 相同的 macro AUC。"""
    model.eval()
    probabilities, labels, subjects, studies = [], [], [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    with torch.inference_mode():
        for x, y, batch_subjects, batch_studies in loader:
            logits = model(x.to(device))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(y.numpy())
            subjects.extend(map(str, batch_subjects))
            studies.extend(map(str, batch_studies))
    grouped = aggregate_study_probabilities(subjects, studies,
                                            np.concatenate(probabilities), np.concatenate(labels))
    return calculate_metrics(grouped['labels'], grouped['probabilities'], THRESHOLD), grouped


def train_component():
    """训练三模型中的一个分支，保存其最佳独立 valid 候选供最终融合。"""
    import os
    from torchvision.models import EfficientNet_B3_Weights, ConvNeXt_Tiny_Weights, DenseNet121_Weights

    recipes = {
        'efficientnet_b3': (300, 4, EfficientNet_B3_Weights.IMAGENET1K_V1,
                            'efficientnet_b3_rwightman-b3899882.pth',
                            'b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f'),
        'convnext_tiny': (384, 2, ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
                          'convnext_tiny-983f1562.pth',
                          '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'),
        'densenet121': (384, 2, DenseNet121_Weights.IMAGENET1K_V1,
                         'densenet121-a639ec97.pth',
                         'a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395'),
    }
    architecture = os.environ.get('CXR_COMPONENT', 'efficientnet_b3').lower()
    if architecture not in recipes:
        raise ValueError('CXR_COMPONENT 必须为 efficientnet_b3、convnext_tiny 或 densenet121。')
    image_size, default_batch, weights, weight_file, expected_hash = recipes[architecture]
    batch_size = int(os.environ.get('CXR_COMPONENT_BATCH_SIZE', str(default_batch)))
    epochs = int(os.environ.get('CXR_COMPONENT_EPOCHS', '3'))
    init_mode = os.environ.get('CXR_COMPONENT_INIT', 'resume').lower()
    if init_mode not in {'resume', 'imagenet'}:
        raise ValueError('CXR_COMPONENT_INIT 必须为 resume 或 imagenet。')
    min_free_mb = int(os.environ.get('CXR_MIN_FREE_GPU_MB', '5000'))
    memory_fraction = float(os.environ.get('CXR_GPU_MEMORY_FRACTION', '0.55'))
    if batch_size < 2 or epochs < 1 or not 0 < memory_fraction <= 1:
        raise ValueError('B3 batch、epochs 或 CUDA 显存比例设置无效。')
    if DEVICE.type != 'cuda':
        raise RuntimeError('本次训练要求 CUDA；未检测到 GPU，不启动耗时的 CPU 训练。')
    free_mb = torch.cuda.mem_get_info(DEVICE)[0] / 1024 ** 2
    print('启动前空闲显存: %.0f MiB；最低要求: %d MiB' % (free_mb, min_free_mb), flush=True)
    if free_mb < min_free_mb:
        raise RuntimeError('GPU 空闲显存不足，不影响已有训练任务。')
    torch.cuda.set_per_process_memory_fraction(memory_fraction, DEVICE)
    torch.set_num_threads(NUM_THREADS)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    training, validation = create_dataset(DATA_ROOT / 'train.csv', DATA_ROOT / 'valid.csv',
                                          DATA_ROOT / 'train', DATA_ROOT / 'valid',
                                          image_size, augment=AUGMENT)
    if len(training) % batch_size == 1:
        raise ValueError('训练图片会产生单张末批，请将 CXR_B3_BATCH_SIZE 改为整除训练图片数的值。')
    record_dir = DATA_ROOT.parent / '项目文档' / '训练记录' / 'submission2' / architecture
    logger = TrainingLogger(record_dir)
    logger.write('%s 独立划分: train=%d 张, valid=%d 张；输入=%d；batch=%d；epochs=%d；显存上限=%.0f%%' %
                 (architecture, len(training), len(validation), image_size, batch_size, epochs, 100 * memory_fraction))
    source_path = SUBMISSION_DIR / 'pretrain_model' / weight_file
    if not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('%s 官方权重缺失或 SHA-256 不匹配。' % architecture)
    model = ImageModel(CLASS_NUM, DROPOUT, architecture).to(DEVICE)
    original_model_path = SUBMISSION_DIR / 'model' / ('candidate_%s.pth' % architecture)
    original_config_path = CANDIDATE_CONFIG_DIR / ('candidate_%s.json' % architecture)
    trial_dir = SUBMISSION_DIR.parent / '项目文档' / '训练记录' / 'submission2' / '续训候选'
    trial_dir.mkdir(parents=True, exist_ok=True)
    model_path = trial_dir / original_model_path.name
    config_path = trial_dir / original_config_path.name
    best_auc = float('-inf')
    previous_epoch = 0
    if init_mode == 'resume':
        source_model_path, source_config_path = original_model_path, original_config_path
        if model_path.is_file() and config_path.is_file():
            source_model_path, source_config_path = model_path, config_path
        if not source_model_path.is_file() or not source_config_path.is_file():
            raise FileNotFoundError('续训需要已有的分支权重与配置。')
        prior = json.loads(source_config_path.read_text(encoding='utf-8'))
        checkpoint = torch.load(source_model_path, map_location='cpu', weights_only=True)
        if checkpoint.get('architecture') != architecture or prior.get('architecture') != architecture:
            raise ValueError('续训分支架构与候选权重不一致。')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        best_auc = float(prior['best_macro_auc'])
        previous_epoch = int(prior.get('best_epoch', 0))
        logger.write('从 %s 续训；此前最佳独立 valid AUC=%.8f。' % (source_model_path, best_auc))
    elif architecture == 'densenet121':
        load_public_densenet(model, path=source_path, expected_sha256=expected_hash,
                             output=logger.write)
    else:
        state = torch.load(source_path, map_location='cpu', weights_only=True)
        state = {key: value for key, value in state.items() if not key.startswith('classifier.')}
        missing, unexpected = model.backbone.load_state_dict(state, strict=False)
        if not missing or any(not key.startswith('classifier.') for key in missing) or unexpected:
            raise ValueError('%s 公开预训练权重与分类头不匹配。' % architecture)
    optimizer = optim.AdamW([
        {'params': model.backbone.features.parameters(), 'lr': float(os.environ.get('CXR_BACKBONE_LR', '1e-6' if init_mode == 'resume' else '1e-5'))},
        {'params': model.backbone.classifier.parameters(), 'lr': float(os.environ.get('CXR_HEAD_LR', '3e-5' if init_mode == 'resume' else '3e-4'))},
    ], weight_decay=1e-4)
    criterion = AsymmetricLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    loader = DataLoader(training, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS,
                        persistent_workers=NUM_WORKERS > 0, pin_memory=True,
                        generator=torch.Generator().manual_seed(SEED))
    baseline_auc = 0.7837364150221484
    logger.write('原 submission 独立 valid Study macro AUC=%.8f；单分支只作候选，最终按三模型融合 AUC 决定更新。' % baseline_auc)
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total_loss, completed = 0.0, 0
        reporter = ProgressReporter('%s 训练 epoch %d/%d' % (architecture, epoch, epochs), len(training), output=logger.write).start()
        try:
            for x, y, _subjects, _studies in loader:
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', enabled=USE_AMP):
                    logits = model(x)
                    loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError('%s 训练损失非有限值，停止训练。' % architecture)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                completed += len(y)
                total_loss += loss.item() * len(y)
                reporter.update(completed, 'loss=%.5f' % (total_loss / completed))
        finally:
            reporter.stop()
        metrics, _grouped = evaluate_candidate(model, validation, batch_size, DEVICE)
        auc = float(metrics['macro_auc'])
        logger.write('epoch %d/%d | train loss=%.6f | valid Study macro AUC=%.8f | %.1fs' %
                     (epoch, epochs, total_loss / completed, auc, time.time() - started))
        if math.isfinite(auc) and auc > best_auc:
            best_auc = auc
            checkpoint = {'architecture': architecture,
                          'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()}}
            temporary = model_path.with_suffix('.pth.tmp')
            torch.save(checkpoint, temporary)
            temporary.replace(model_path)
            config = {'architecture': architecture, 'image_size': image_size,
                      'dropout': DROPOUT, 'threshold': THRESHOLD,
                      'category_ids': CATEGORY_IDS, 'label_names': LABEL_NAMES,
                      'submission_columns': ['Subject_id', 'Study_id', 'Predict_class', 'Probability'],
                      'checkpoint_file': model_path.name, 'best_macro_auc': auc,
                      'baseline_macro_auc': baseline_auc, 'selection_metric': 'independent_valid_study_macro_auc',
                      'pretrain_url': weights.url, 'pretrain_sha256': expected_hash,
                      'best_epoch': previous_epoch + epoch, 'seed': SEED}
            config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
            logger.write('独立 valid 分支 AUC 提升，已保存 %s 候选，尚未替换提交模型。' % architecture)
    logger.write('训练完成；%s 最佳独立 valid AUC=%.8f；原基线=%.8f。' % (architecture, best_auc, baseline_auc))
    return best_auc


def finalize_three_model_ensemble():
    """Validate resumed branches and promote only if the current ensemble improves."""
    from model import ImageDataset
    from predict import predict
    from utils import load_records

    names = ('efficientnet_b3', 'convnext_tiny', 'densenet121')
    sizes = {'efficientnet_b3': 300, 'convnext_tiny': 384, 'densenet121': 384}
    current_config_path = SUBMISSION_DIR / 'model' / 'three_model_config.json'
    current_config = json.loads(current_config_path.read_text(encoding='utf-8'))
    baseline_auc = max(0.7837364150221484, float(current_config['best_macro_auc']))
    trial_dir = SUBMISSION_DIR.parent / '项目文档' / '训练记录' / 'submission2' / '续训候选'
    promoted = {}
    records = load_records(DATA_ROOT / 'valid.csv', DATA_ROOT / 'valid', labeled=True)
    reference = None
    probabilities = []
    individual_auc = {}
    device = DEVICE
    for name in names:
        model_path = SUBMISSION_DIR / 'model' / ('candidate_%s.pth' % name)
        config_path = CANDIDATE_CONFIG_DIR / ('candidate_%s.json' % name)
        if not model_path.is_file() or not config_path.is_file():
            raise FileNotFoundError('缺少三模型分支候选: %s' % name)
        trial_path = trial_dir / model_path.name
        trial_config_path = trial_dir / config_path.name
        if trial_path.is_file() and trial_config_path.is_file():
            original_auc = float(json.loads(config_path.read_text(encoding='utf-8'))['best_macro_auc'])
            trial_auc = float(json.loads(trial_config_path.read_text(encoding='utf-8'))['best_macro_auc'])
            if trial_auc > original_auc:
                promoted[name] = (trial_path, trial_config_path, model_path, config_path)
                model_path, config_path = trial_path, trial_config_path
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('architecture') != name or int(config.get('image_size', 0)) != sizes[name]:
            raise ValueError('分支配置与预定架构/输入尺寸不一致: %s' % name)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        if checkpoint.get('architecture') != name:
            raise ValueError('分支权重架构不一致: %s' % name)
        model = ImageModel(CLASS_NUM, DROPOUT, name)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.to(device).eval()
        dataset = ImageDataset(records, sizes[name], labeled=True, augment=False)
        metrics, grouped = evaluate_candidate(model, dataset, 2, device)
        individual_auc[name] = float(metrics['macro_auc'])
        if reference is None:
            reference = grouped
        elif (grouped['study_ids'] != reference['study_ids'] or
              grouped['subject_ids'] != reference['subject_ids'] or
              not np.array_equal(grouped['labels'], reference['labels'])):
            raise ValueError('三个分支的验证 Study 或标签不一致。')
        probabilities.append(grouped['probabilities'])
        print('%s 独立 valid Study macro AUC=%.8f' % (name, individual_auc[name]), flush=True)
        del model, checkpoint
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    # 仅在独立 valid 上，从训练前规定的小网格选择正权重；不读取 test 标签。
    candidates = []
    for b3_tenths in range(1, 9):
        for conv_tenths in range(1, 10 - b3_tenths):
            dense_tenths = 10 - b3_tenths - conv_tenths
            if dense_tenths < 1:
                continue
            weights = np.array([b3_tenths, conv_tenths, dense_tenths], dtype=np.float64) / 10
            blended = sum(weight * prob for weight, prob in zip(weights, probabilities))
            metrics = calculate_metrics(reference['labels'], blended, THRESHOLD)
            candidates.append((float(metrics['macro_auc']), weights))
    ensemble_auc, chosen_weights = max(candidates, key=lambda item: item[0])
    print('三模型融合 AUC=%.8f；权重=%s；原 submission AUC=%.8f' %
          (ensemble_auc, chosen_weights.tolist(), baseline_auc), flush=True)
    if not math.isfinite(ensemble_auc) or ensemble_auc <= baseline_auc:
        print('未超过当前三模型独立 valid AUC，保留原模型和 submission2/submission.csv。', flush=True)
        return ensemble_auc
    config = {
        'architectures': list(names), 'image_sizes': sizes,
        'checkpoint_files': {name: 'candidate_%s.pth' % name for name in names},
        'blend_weights': {name: float(weight) for name, weight in zip(names, chosen_weights)},
        'category_ids': CATEGORY_IDS, 'label_names': LABEL_NAMES,
        'submission_columns': ['Subject_id', 'Study_id', 'Predict_class', 'Probability'],
        'dropout': DROPOUT, 'threshold': THRESHOLD, 'best_macro_auc': ensemble_auc,
        'baseline_macro_auc': baseline_auc, 'individual_macro_auc': individual_auc,
        'selection_metric': 'independent_valid_study_macro_auc',
        'saved_at': datetime.now().astimezone().isoformat(timespec='seconds'),
    }
    path = SUBMISSION_DIR / 'model' / 'three_model_config.json'
    backup_dir = trial_dir / '回退备份'
    backup_dir.mkdir(parents=True, exist_ok=True)
    for _name, (_trial, _trial_config, model_target, config_target) in promoted.items():
        shutil.copy2(model_target, backup_dir / model_target.name)
        shutil.copy2(config_target, backup_dir / config_target.name)
    shutil.copy2(path, backup_dir / path.name)
    try:
        for _name, (trial, trial_config, model_target, config_target) in promoted.items():
            shutil.copy2(trial, model_target)
            shutil.copy2(trial_config, config_target)
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
        trial_csv = trial_dir / 'submission2_trial.csv'
        result = predict(device=device, output_csv=trial_csv)
        if result['row_count'] != 14140 or result['study_count'] != 1414:
            raise ValueError('三模型预测 CSV 尺寸异常。')
        trial_csv.replace(SUBMISSION_DIR / 'submission.csv')
    except Exception:
        for _name, (_trial, _trial_config, model_target, config_target) in promoted.items():
            shutil.copy2(backup_dir / model_target.name, model_target)
            shutil.copy2(backup_dir / config_target.name, config_target)
        shutil.copy2(backup_dir / path.name, path)
        raise
    print('三模型已通过 AUC 门槛并生成 CSV: %s' % result['output_csv'], flush=True)
    return ensemble_auc


if __name__ == "__main__":
    import os
    if os.environ.get('CXR_COMPONENT', '').lower() == 'finalize':
        finalize_three_model_ensemble()
    else:
        train_component()
