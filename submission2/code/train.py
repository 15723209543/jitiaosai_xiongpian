import csv
import hashlib
import json
import math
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
    ARCHITECTURE, AUGMENT, BASELINE_AUC_TOLERANCE, BATCH_SIZE,
    CANDIDATE_CONFIG_PATH, CANDIDATE_MODEL_PATH, CLASS_NUM, CONFIG_PATH,
    DATA_ROOT, DROPOUT, EARLY_STOPPING_PATIENCE, EPOCHS, EXPERIMENT_CONFIG_PATH,
    EXPERIMENT_MODEL_PATH, EXPERIMENT_NAME, GRADIENT_CLIP_NORM, IMAGE_SIZE,
    LOSS, MODEL_PATH, NUM_THREADS, NUM_WORKERS, RECORD_DIR, RESNET_INIT,
    RESNET_FEATURE_LEARNING_RATE, RESNET_HEAD_LEARNING_RATE, RESNET_PRETRAIN_PATH,
    RESNET_PRETRAIN_SHA256, RESNET_PRETRAIN_URL, SECOND_ARCHITECTURE,
    SEED, STEM, THRESHOLD, USE_AMP, WEIGHT_DECAY, ProgressReporter,
    TrainingLogger, calculate_metrics, choose_blend_weight, is_lfs_pointer,
)

LABEL_NAMES = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation",
    "Pneumonia", "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity",
    "Pleural Effusion", "No Finding",
]
CATEGORY_IDS = list(range(1, CLASS_NUM + 1))
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def calculate_pos_weight(train_dataset, device=None):
    labels = torch.stack([torch.as_tensor(r["labels"], dtype=torch.float32)
                          for r in train_dataset.records])
    if labels.ndim != 2 or labels.shape[1] != CLASS_NUM or not torch.isin(labels, torch.tensor([0., 1.])).all():
        raise ValueError("训练标签必须为十维0/1向量。")
    positive = labels.sum(0)
    negative = len(labels) - positive
    if (positive <= 0).any() or (negative <= 0).any():
        raise ValueError("加权 BCE 要求训练集每个类别均含正负样本。")
    return torch.sqrt(negative / positive).to(DEVICE if device is None else device)


def save_best_checkpoint(states, config_data, model_path=EXPERIMENT_MODEL_PATH, config_path=EXPERIMENT_CONFIG_PATH):
    """来源：原单模型原子保存流程复用；在一个 PTH 中保存对应融合的完整参数组合。"""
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


def load_public_resnet(model, path=RESNET_PRETRAIN_PATH,
                       expected_sha256=RESNET_PRETRAIN_SHA256, output=print):
    """来源：复用上方公开权重的 SHA-256 核验思路；只迁移 ImageNet ResNet18 特征层。"""
    path = Path(path)
    if not path.is_file() or is_lfs_pointer(path):
        raise FileNotFoundError("缺少实际的 ImageNet ResNet18 权重: %s" % path)
    actual_sha256 = file_sha256(path)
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


def create_resnet_optimizer(model, feature_lr=RESNET_FEATURE_LEARNING_RATE,
                            head_lr=RESNET_HEAD_LEARNING_RATE, weight_decay=WEIGHT_DECAY):
    """来源：复用 EfficientNet 分层学习率；预训练特征层小步更新，十类新分类头较快学习。"""
    return optim.AdamW([
        {"params": (parameter for name, parameter in model.backbone.named_parameters()
                    if not name.startswith("fc.")), "lr": feature_lr},
        {"params": model.backbone.fc.parameters(), "lr": head_lr},
    ], weight_decay=weight_decay)



def file_sha256(path):
    """来源：本项目自行编写；分块计算 SHA-256，兼容旧版 Python。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_required_pair(model_path, config_path):
    """训练阶段必须读取完整双模型，禁止回退到单模型或随机初始化。"""
    model_path, config_path = Path(model_path), Path(config_path)
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("需要完整双模型参数和配置: %s, %s" % (model_path, config_path))
    if is_lfs_pointer(model_path):
        raise FileNotFoundError("模型仍是 Git LFS 指针，请先下载实际权重: %s" % model_path)
    predictor = load_predictor(model_path=model_path, config_path=config_path,
                               device=torch.device("cpu"))
    config = predictor["config"]
    if (config.get("image_size") != IMAGE_SIZE or config.get("stem") != STEM or
            float(config.get("dropout", 0.2)) != DROPOUT or
            config.get("label_names") != LABEL_NAMES or
            config.get("aggregation", "mean") != "mean" or
            float(config.get("threshold", 0.5)) != THRESHOLD):
        raise ValueError("第一阶段须沿用来源模型的尺寸、stem、dropout、标签和 Study 聚合口径。")
    return predictor


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def same_validation(reference, current):
    if (reference["subject_ids"] != current["subject_ids"] or
            reference["study_ids"] != current["study_ids"] or
            not np.array_equal(reference["labels"], current["labels"])):
        raise ValueError("验证患者、Study 顺序或标签发生变化，拒绝比较与融合。")


def validation_fingerprint(studies):
    payload = json.dumps([studies["subject_ids"], studies["study_ids"],
                          studies["labels"].tolist()], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fusion_at_weight(studies, weight):
    return calculate_metrics(studies["labels"],
                             weight * studies["probabilities"][ARCHITECTURE] +
                             (1 - weight) * studies["probabilities"][SECOND_ARCHITECTURE], THRESHOLD)


def choose_current_fusion(studies):
    return choose_blend_weight(studies["labels"], studies["probabilities"][ARCHITECTURE],
                               studies["probabilities"][SECOND_ARCHITECTURE], THRESHOLD)


def save_validation_predictions(path, studies, weight):
    """Unicode ID 数组可用 allow_pickle=False 读取，保留患者级配对分析所需字段。"""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    a, b = (studies["probabilities"][name] for name in (ARCHITECTURE, SECOND_ARCHITECTURE))
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(file, subject_ids=np.asarray(studies["subject_ids"], dtype=str),
                                study_ids=np.asarray(studies["study_ids"], dtype=str),
                                labels=studies["labels"], resnet_probabilities=a,
                                efficientnet_probabilities=b, blend_weight=weight,
                                probabilities=weight * a + (1 - weight) * b)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def batch_size_without_singleton(image_count, preferred_batch_size):
    if image_count < 2 or preferred_batch_size < 2:
        raise ValueError("至少需要两张训练图片且批量至少为2。")
    for batch_size in range(min(image_count, preferred_batch_size), 1, -1):
        if image_count % batch_size != 1:
            return batch_size
    raise ValueError("无法避免单张末批。")


def should_accept(candidate_auc, baseline_auc, accepted_auc):
    return (math.isfinite(candidate_auc) and candidate_auc > baseline_auc and
            candidate_auc > accepted_auc)


def evaluate(models, dataset, logger):
    metrics, studies = evaluate_models(models, dataset, BATCH_SIZE, DEVICE, THRESHOLD,
                                       logger.write, num_workers=NUM_WORKERS)
    if any(not math.isfinite(metrics[name]["macro_auc"]) for name in models):
        raise ValueError("验证 AUROC 无效，停止训练。")
    return metrics, studies


def log_metrics(logger, prefix, metrics):
    for name, metric in metrics.items():
        logger.write("%s | %s loss=%.5f, acc=%.5f, auc=%.8f, f1=%.5f" %
                     (prefix, name, metric["loss"], metric["accuracy"],
                      metric["macro_auc"], metric["macro_f1"]))
        logger.write("%s | %s 各类 AUC: %s" % (prefix, name, metric["per_class_auc"]))


def load_previous_accepted(source_hash, fingerprint, frozen_state, valid_dataset, reference, logger):
    exists = (EXPERIMENT_MODEL_PATH.exists(), EXPERIMENT_CONFIG_PATH.exists())
    if not any(exists):
        return None, -float("inf")
    if not all(exists):
        raise FileNotFoundError("第一阶段已接纳模型与配置不完整，拒绝覆盖。")
    previous = load_required_pair(EXPERIMENT_MODEL_PATH, EXPERIMENT_CONFIG_PATH)
    config = previous["config"]
    if (config.get("accepted") is not True or
            config.get("source_checkpoint_sha256") != source_hash or
            config.get("validation_fingerprint") != fingerprint):
        raise ValueError("已有第一阶段结果的来源权重或验证集不一致，请使用独立实验目录。")
    previous_b = previous["models"][SECOND_ARCHITECTURE].state_dict()
    if (set(previous_b) != set(frozen_state) or
            any(not torch.equal(previous_b[key].cpu(), value) for key, value in frozen_state.items())):
        raise ValueError("已有第一阶段结果的 EfficientNet 与固定来源模型不一致。")
    _, studies = evaluate(previous["models"], valid_dataset, logger)
    same_validation(reference, studies)
    score = fusion_at_weight(studies, previous["blend_weight"])["macro_auc"]
    recorded = float(config["best_macro_auc"])
    if not math.isfinite(recorded) or abs(recorded - score) > BASELINE_AUC_TOLERANCE:
        raise ValueError("已有第一阶段结果无法复现，请先核对验证集和预处理。")
    logger.write("已有已接纳模型重测 AUROC=%.8f，记录值=%.8f。" % (score, recorded))
    previous["models"][SECOND_ARCHITECTURE].cpu()
    return previous, max(score, recorded)


def prepare_candidate_models(source_models, previous=None, output=print):
    if RESNET_INIT == "imagenet":
        # 原模型与历史候选的构建不会影响新分类头的固定种子初始化。
        torch.manual_seed(SEED)
        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        a = ImageModel(CLASS_NUM, DROPOUT, ARCHITECTURE, STEM, input_normalization="imagenet")
        load_public_resnet(a, output=output)
    else:
        if previous is None:
            raise FileNotFoundError("resume 需要第一阶段已接纳模型；首次实验请使用 imagenet。")
        a = previous["models"][ARCHITECTURE]
    models = {ARCHITECTURE: a, SECOND_ARCHITECTURE: source_models[SECOND_ARCHITECTURE]}
    models[ARCHITECTURE].requires_grad_(True)
    models[SECOND_ARCHITECTURE].requires_grad_(False)
    models[SECOND_ARCHITECTURE].eval()
    return models


def train(train_dataset, valid_dataset, output_dim=CLASS_NUM):
    """第一阶段：训练新 ResNet，固定成熟 EfficientNet，分别管理候选进步与结果接纳。"""
    torch.set_num_threads(NUM_THREADS)
    if output_dim != CLASS_NUM or EPOCHS <= 0 or LOSS not in {"bce", "weighted_bce"}:
        raise ValueError("要求十类输出、正训练轮数及 bce/weighted_bce 损失。")
    if (train_dataset.image_size != IMAGE_SIZE or valid_dataset.image_size != IMAGE_SIZE or
            valid_dataset.augment):
        raise ValueError("训练/验证尺寸必须匹配，验证集禁止随机增强。")
    torch.manual_seed(SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True

    # 先要求真实源权重；缺失时不创建模型输出、不回退为随机固定模型。
    source = load_required_pair(MODEL_PATH, CONFIG_PATH)
    source_hash, config_hash = file_sha256(MODEL_PATH), file_sha256(CONFIG_PATH)
    logger = TrainingLogger(RECORD_DIR)
    history_path = logger.path.with_suffix(".csv")
    logger.write("实验: %s | device=%s, 图片 train=%d, valid=%d, 输入=%d, batch=%d" %
                 (EXPERIMENT_NAME, DEVICE, len(train_dataset), len(valid_dataset), IMAGE_SIZE, BATCH_SIZE))
    logger.write("来源: %s | SHA-256=%s" % (MODEL_PATH, source_hash))
    logger.write("只训练 ResNet；EfficientNet 全部参数冻结并始终 eval，BN/Dropout 固定。")
    logger.write("最多 %d 轮；候选自身连续 %d 轮无提升早停，与是否超过原模型分开判断。" %
                 (EPOCHS, EARLY_STOPPING_PATIENCE))

    source_metrics, reference = evaluate(source["models"], valid_dataset, logger)
    recorded_combo = fusion_at_weight(reference, source["blend_weight"])
    recorded_auc = float(source["config"].get("best_macro_auc", float("nan")))
    log_metrics(logger, "原双模型重测", source_metrics)
    logger.write("原配置融合重测 auc=%.8f，历史记录 auc=%.8f。" %
                 (recorded_combo["macro_auc"], recorded_auc))
    if (not math.isfinite(recorded_auc) or
            abs(recorded_combo["macro_auc"] - recorded_auc) > BASELINE_AUC_TOLERANCE):
        raise ValueError("原双模型实测 AUROC 与配置不符，请先核对数据、环境和预处理。")
    control_weight, control_combo = choose_current_fusion(reference)
    baseline_auc = max(recorded_combo["macro_auc"], control_combo["macro_auc"])
    fingerprint = validation_fingerprint(reference)
    save_validation_predictions(logger.path.with_suffix(".source.npz"), reference, control_weight)
    frozen_state = cpu_state(source["models"][SECOND_ARCHITECTURE])
    previous, accepted_auc = load_previous_accepted(
        source_hash, fingerprint, frozen_state, valid_dataset, reference, logger)
    retained_model = EXPERIMENT_MODEL_PATH if previous is not None else MODEL_PATH
    retained_config = EXPERIMENT_CONFIG_PATH if previous is not None else CONFIG_PATH
    models = prepare_candidate_models(source["models"], previous, logger.write)
    initial_a_path = RESNET_PRETRAIN_PATH if RESNET_INIT == "imagenet" else EXPERIMENT_MODEL_PATH
    initial_a_hash = RESNET_PRETRAIN_SHA256 if RESNET_INIT == "imagenet" else file_sha256(initial_a_path)
    logger.write("ResNet 初始化=%s | 来源=%s | SHA-256=%s；优化器重新建立。" %
                 (RESNET_INIT, initial_a_path, initial_a_hash))
    # 释放旧 ResNet 与已重测历史候选，仅保留固定 B 和当前 A。
    del previous
    source_config = source["config"]
    del source
    candidate_metrics, epoch0 = evaluate(models, valid_dataset, logger)
    same_validation(reference, epoch0)
    epoch0_weight, epoch0_combo = choose_current_fusion(epoch0)
    log_metrics(logger, "候选 epoch 0", candidate_metrics)
    logger.write("原模型对照 auc=%.8f | 候选 epoch0 auc=%.8f；候选进步和结果接纳独立计数。" %
                 (baseline_auc, epoch0_combo["macro_auc"]))
    save_validation_predictions(logger.path.with_suffix(".epoch0.npz"), epoch0, epoch0_weight)

    train_batch_size = batch_size_without_singleton(len(train_dataset), BATCH_SIZE)
    dataloader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED), num_workers=NUM_WORKERS,
                            persistent_workers=NUM_WORKERS > 0, pin_memory=DEVICE.type == "cuda")
    criterion = nn.BCEWithLogitsLoss(pos_weight=calculate_pos_weight(train_dataset)
                                     if LOSS == "weighted_bce" else None)
    optimizer = create_resnet_optimizer(models[ARCHITECTURE])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6,
        threshold=0.0, threshold_mode="abs")
    scheduler.step(epoch0_combo["macro_auc"])
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_candidate_auc, best_candidate_epoch = epoch0_combo["macro_auc"], 0
    best_individual_auc = candidate_metrics[ARCHITECTURE]["macro_auc"]
    personal_best_probabilities = epoch0["probabilities"][ARCHITECTURE].copy()
    no_improvement, accepted_epoch = 0, None
    fields = ["epoch", "resnet_train_loss", "resnet_train_accuracy",
              "efficientnet_train_loss", "efficientnet_train_accuracy",
              "resnet_valid_loss", "resnet_valid_accuracy", "resnet_valid_auc",
              "efficientnet_valid_loss", "efficientnet_valid_accuracy", "efficientnet_valid_auc",
              "current_ensemble_auc", "current_ensemble_f1", "resnet_blend_weight",
              "personal_best_ensemble_auc", "best_candidate_auc", "baseline_auc",
              "accepted_auc", "accepted_this_epoch", "no_improvement",
              "resnet_feature_lr", "resnet_head_lr", "next_resnet_feature_lr",
              "next_resnet_head_lr", "efficientnet_frozen"]

    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        models[ARCHITECTURE].train()
        models[SECOND_ARCHITECTURE].eval()
        epoch_lrs = [group["lr"] for group in optimizer.param_groups]
        total_loss, correct, samples, labels_count = 0.0, 0, 0, 0
        logger.write("epoch %d | 实际lr 特征=%.9g, 分类头=%.9g | EfficientNet 冻结 eval。" %
                     (epoch, *epoch_lrs))
        reporter = ProgressReporter("ResNet训练 epoch %d/%d（图片）" % (epoch, EPOCHS),
                                    len(train_dataset), output=logger.write).start()
        try:
            for x, y, _subjects, _studies in dataloader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                    logits = models[ARCHITECTURE](x)
                    loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("ResNet 训练损失非有限值，停止训练。")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(models[ARCHITECTURE].parameters(), GRADIENT_CLIP_NORM,
                                         error_if_nonfinite=not amp_enabled)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(y)
                samples += len(y)
                labels_count += y.numel()
                correct += ((torch.sigmoid(logits.detach()) >= THRESHOLD) == (y >= 0.5)).sum().item()
                reporter.update(samples, "A loss=%.5f, acc=%.5f | B冻结" %
                                (total_loss / samples, correct / labels_count))
        finally:
            reporter.stop()
        metrics, studies = evaluate(models, valid_dataset, logger)
        same_validation(reference, studies)
        log_metrics(logger, "epoch %d" % epoch, metrics)
        weight, combo = choose_current_fusion(studies)
        score = combo["macro_auc"]
        if metrics[ARCHITECTURE]["macro_auc"] > best_individual_auc:
            best_individual_auc = metrics[ARCHITECTURE]["macro_auc"]
            personal_best_probabilities = studies["probabilities"][ARCHITECTURE].copy()
        _, personal_combo = choose_blend_weight(studies["labels"], personal_best_probabilities,
                                                studies["probabilities"][SECOND_ARCHITECTURE], THRESHOLD)
        scheduler.step(score)
        improved_candidate = score > best_candidate_auc
        if improved_candidate:
            best_candidate_auc, best_candidate_epoch, no_improvement = score, epoch, 0
        else:
            no_improvement += 1
        accepted = should_accept(score, baseline_auc, accepted_auc)
        if improved_candidate or accepted:
            states = {ARCHITECTURE: cpu_state(models[ARCHITECTURE]), SECOND_ARCHITECTURE: frozen_state}
            config = {
                "experiment_name": EXPERIMENT_NAME, "training_stage": 1,
                "architectures": [ARCHITECTURE, SECOND_ARCHITECTURE], "stem": STEM,
                "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
                "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "train_batch_size": train_batch_size,
                "num_workers": NUM_WORKERS, "num_threads": NUM_THREADS, "dropout": DROPOUT,
                "threshold": THRESHOLD, "aggregation": "mean",
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                "blend_weight": weight, "best_macro_auc": score, "best_macro_f1": combo["macro_f1"],
                "per_class_auc": combo["per_class_auc"], "saved_epoch": epoch,
                "individual_auc": {name: metrics[name]["macro_auc"] for name in models},
                "best_individual_auc": {ARCHITECTURE: best_individual_auc,
                                        SECOND_ARCHITECTURE: source_metrics[SECOND_ARCHITECTURE]["macro_auc"]},
                "pretrained": {ARCHITECTURE: "ImageNet-1K（resume 时加载第一阶段已接纳模型）",
                               SECOND_ARCHITECTURE: "原双模型最佳权重（冻结）"},
                "pretrain_url": source_config.get("pretrain_url"),
                "pretrain_sha256": source_config.get("pretrain_sha256"),
                "resnet_pretrain_url": RESNET_PRETRAIN_URL, "resnet_pretrain_sha256": RESNET_PRETRAIN_SHA256,
                "input_normalization": {ARCHITECTURE: models[ARCHITECTURE].input_normalization,
                                        SECOND_ARCHITECTURE: "imagenet"},
                "source_checkpoint": str(MODEL_PATH), "source_checkpoint_sha256": source_hash,
                "resnet_initial_checkpoint": str(initial_a_path), "resnet_initial_checkpoint_sha256": initial_a_hash,
                "source_config_sha256": config_hash, "validation_fingerprint": fingerprint,
                "baseline_macro_auc": baseline_auc, "source_recorded_macro_auc": recorded_auc,
                "candidate_epoch0_auc": epoch0_combo["macro_auc"],
                "frozen_models": [SECOND_ARCHITECTURE], "initialization_mode": RESNET_INIT,
                "restart_policy": "fresh_imagenet_or_accepted_weights_new_optimizer",
                "optimizer": "AdamW", "learning_rates": {"resnet18_features": RESNET_FEATURE_LEARNING_RATE,
                                                           "resnet18_head": RESNET_HEAD_LEARNING_RATE},
                "learning_rates_at_saved_epoch": {"features": epoch_lrs[0], "head": epoch_lrs[1]},
                "scheduler": {"monitor": "current_ensemble_auc", "epoch0_baseline": True,
                              "factor": 0.5, "patience": 2, "min_lr": 1e-6, "threshold": 0.0},
                "weight_decay": WEIGHT_DECAY, "loss": LOSS,
                "pos_weight": None if criterion.pos_weight is None else criterion.pos_weight.tolist(),
                "augmentation": train_dataset.augment, "amp": amp_enabled,
                "gradient_clip_norm": GRADIENT_CLIP_NORM, "seed": SEED,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "early_stopping_monitor": "candidate_run_best_auc",
                "selection_metric": "study_macro_auc", "selection_weights": "current_epoch",
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            if improved_candidate:
                candidate_config = dict(config, checkpoint_file=CANDIDATE_MODEL_PATH.name, accepted=False)
                save_best_checkpoint(states, candidate_config, CANDIDATE_MODEL_PATH, CANDIDATE_CONFIG_PATH)
                save_validation_predictions(logger.path.with_suffix(".candidate_best.npz"), studies, weight)
            if accepted:
                accepted_config = dict(config, checkpoint_file=EXPERIMENT_MODEL_PATH.name, accepted=True)
                save_best_checkpoint(states, accepted_config, EXPERIMENT_MODEL_PATH, EXPERIMENT_CONFIG_PATH)
                save_validation_predictions(logger.path.with_suffix(".accepted_best.npz"), studies, weight)
                accepted_auc, accepted_epoch = score, epoch
                retained_model, retained_config = EXPERIMENT_MODEL_PATH, EXPERIMENT_CONFIG_PATH

        record = {
            "epoch": epoch, "resnet_train_loss": total_loss / samples,
            "resnet_train_accuracy": correct / labels_count,
            "efficientnet_train_loss": None, "efficientnet_train_accuracy": None,
            "resnet_valid_loss": metrics[ARCHITECTURE]["loss"],
            "resnet_valid_accuracy": metrics[ARCHITECTURE]["accuracy"],
            "resnet_valid_auc": metrics[ARCHITECTURE]["macro_auc"],
            "efficientnet_valid_loss": metrics[SECOND_ARCHITECTURE]["loss"],
            "efficientnet_valid_accuracy": metrics[SECOND_ARCHITECTURE]["accuracy"],
            "efficientnet_valid_auc": metrics[SECOND_ARCHITECTURE]["macro_auc"],
            "current_ensemble_auc": score, "current_ensemble_f1": combo["macro_f1"],
            "resnet_blend_weight": weight, "personal_best_ensemble_auc": personal_combo["macro_auc"],
            "best_candidate_auc": best_candidate_auc, "baseline_auc": baseline_auc,
            "accepted_auc": accepted_auc if math.isfinite(accepted_auc) else None,
            "accepted_this_epoch": accepted, "no_improvement": no_improvement,
            "resnet_feature_lr": epoch_lrs[0], "resnet_head_lr": epoch_lrs[1],
            "next_resnet_feature_lr": optimizer.param_groups[0]["lr"],
            "next_resnet_head_lr": optimizer.param_groups[1]["lr"], "efficientnet_frozen": True,
        }
        with history_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(record)
        logger.write("epoch %d | 当前融合auc=%.8f, 个人最佳参数融合auc=%.8f, 候选最佳auc=%.8f | %s | 无提升=%d/%d | %.1fs" %
                     (epoch, score, personal_combo["macro_auc"], best_candidate_auc,
                      "已接纳新模型" if accepted else "未接纳",
                      no_improvement, EARLY_STOPPING_PATIENCE, time.time() - started))
        logger.write("下轮lr 特征=%.9g, 分类头=%.9g | 当前融合各类 AUC: %s" %
                     (optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"], combo["per_class_auc"]))
        if no_improvement >= EARLY_STOPPING_PATIENCE:
            logger.write("候选自身连续 %d 轮无提升，提前停止。" % no_improvement)
            break

    logger.write("训练完成 | 本次已接纳轮=%s | 候选最佳轮=%d, auc=%.8f | 继续使用模型: %s" %
                 (accepted_epoch, best_candidate_epoch, best_candidate_auc, retained_model))
    return {"best_epoch": accepted_epoch, "best_macro_auc": max(baseline_auc, accepted_auc),
            "best_candidate_epoch": best_candidate_epoch, "best_candidate_auc": best_candidate_auc,
            "model_path": retained_model, "config_path": retained_config,
            "record_path": logger.path, "history_path": history_path}


if __name__ == "__main__":
    datasets = create_dataset(DATA_ROOT / "train.csv", DATA_ROOT / "valid.csv",
                              DATA_ROOT / "train", DATA_ROOT / "valid", IMAGE_SIZE, augment=AUGMENT)
    train(*datasets)
