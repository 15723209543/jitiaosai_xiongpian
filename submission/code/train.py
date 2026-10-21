import csv
import json
import math
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import ImageModel, create_dataset
from predict import evaluate
from settings import (
    ARCHITECTURE, AUGMENT, BATCH_SIZE, CONFIG_PATH, DATA_ROOT, DROPOUT,
    EARLY_STOPPING_PATIENCE, EPOCHS, EXPERIMENT_NAME, GRADIENT_CLIP_NORM,
    IMAGE_SIZE, LEARNING_RATE, LOSS, MODEL_PATH, NUM_WORKERS, RECORD_DIR,
    SEED, STEM, THRESHOLD, USE_AMP, WEIGHT_DECAY,
)
from utils import CLASS_NUM, ProgressReporter, TrainingLogger

LABEL_NAMES = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation",
    "Pneumonia", "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity",
    "Pleural Effusion", "No Finding",
]
CATEGORY_IDS = list(range(1, CLASS_NUM + 1))

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def calculate_pos_weight(train_dataset):
    labels = torch.stack([torch.as_tensor(r["labels"], dtype=torch.float32) for r in train_dataset.records])
    if labels.ndim != 2 or labels.shape[1] != CLASS_NUM or not torch.isin(labels, torch.tensor([0., 1.])).all():
        raise ValueError("训练标签必须为十维0/1向量。")
    positive = labels.sum(0)
    negative = len(labels) - positive
    if (positive <= 0).any() or (negative <= 0).any():
        raise ValueError("加权 BCE 要求训练集每个类别均含正负样本。")
    return torch.sqrt(negative / positive).to(DEVICE)


def save_best_checkpoint(model, config_data):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_temp_path = MODEL_PATH.with_name(MODEL_PATH.name + '.tmp')
    config_temp_path = CONFIG_PATH.with_name(CONFIG_PATH.name + '.tmp')
    model_backup_path = MODEL_PATH.with_name(MODEL_PATH.name + '.backup')
    config_backup_path = CONFIG_PATH.with_name(CONFIG_PATH.name + '.backup')
    try:
        torch.save(model.state_dict(), model_temp_path)
        with config_temp_path.open('w', encoding='utf-8') as file:
            json.dump(config_data, file, ensure_ascii=False, indent=2)
        try:
            saved_state = torch.load(model_temp_path, map_location='cpu', weights_only=True)
        except TypeError:
            saved_state = torch.load(model_temp_path, map_location='cpu')
        if set(saved_state) != set(model.state_dict()):
            raise RuntimeError('临时模型参数不完整，保留原有 best_model.pth。')
        if model_backup_path.exists() or config_backup_path.exists():
            raise RuntimeError('发现上次未清理的模型备份文件，请先检查 当前实验模型目录。')
        model_backed_up = config_backed_up = False
        model_installed = config_installed = False
        try:
            if MODEL_PATH.is_file():
                MODEL_PATH.replace(model_backup_path)
                model_backed_up = True
            if CONFIG_PATH.is_file():
                CONFIG_PATH.replace(config_backup_path)
                config_backed_up = True
            model_temp_path.replace(MODEL_PATH)
            model_installed = True
            config_temp_path.replace(CONFIG_PATH)
            config_installed = True
        except Exception:
            if model_installed:
                MODEL_PATH.unlink(missing_ok=True)
            if config_installed:
                CONFIG_PATH.unlink(missing_ok=True)
            if model_backed_up:
                model_backup_path.replace(MODEL_PATH)
            if config_backed_up:
                config_backup_path.replace(CONFIG_PATH)
            raise
        else:
            model_backup_path.unlink(missing_ok=True)
            config_backup_path.unlink(missing_ok=True)
    finally:
        model_temp_path.unlink(missing_ok=True)
        config_temp_path.unlink(missing_ok=True)


def train(train_dataset, valid_dataset, output_dim=CLASS_NUM):

    if DEVICE.type == "cuda":
        print("=" * 50)
        print("GPU训练已启用")
        print("GPU型号:", torch.cuda.get_device_name(0))
        print("PyTorch版本:", torch.__version__)
        print("CUDA版本:", torch.version.cuda)
        print("GPU显存: %.2f GB" % (
                torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        ))
        print("=" * 50)
    else:
        print("当前使用CPU训练")
        print("PyTorch版本:", torch.__version__)
        print("CUDA是否可用:", torch.cuda.is_available())

    if output_dim != CLASS_NUM or EPOCHS <= 0 or LOSS not in {"bce", "weighted_bce"}:
        raise ValueError("要求十类输出、正训练轮数及 bce/weighted_bce 损失。")
    if train_dataset.image_size != IMAGE_SIZE or valid_dataset.image_size != IMAGE_SIZE:
        raise ValueError("数据集尺寸与当前实验 IMAGE_SIZE 不一致。")
    if valid_dataset.augment:
        raise ValueError("验证集不能启用随机增强。")
    torch.manual_seed(SEED)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    dataloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED), num_workers=NUM_WORKERS,
        persistent_workers=NUM_WORKERS > 0, pin_memory=DEVICE.type == "cuda",
    )
    model = ImageModel(output_dim, DROPOUT, ARCHITECTURE, STEM).to(DEVICE)
    pos_weight = calculate_pos_weight(train_dataset) if LOSS == "weighted_bce" else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    logger = TrainingLogger(RECORD_DIR)
    history_path = logger.path.with_suffix(".csv")
    logger.write("实验: %s | %s, stem=%s, input=%d, device=%s" % (EXPERIMENT_NAME, ARCHITECTURE, STEM, IMAGE_SIZE, DEVICE))
    logger.write("从随机初始化开始，不读取旧权重、不续训。")
    logger.write("AdamW | lr=%g, weight_decay=%g, batch=%d, dropout=%g, loss=%s, augment=%s, AMP=%s" % (
        LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE, DROPOUT, LOSS, train_dataset.augment, amp_enabled))
    logger.write("训练 loss 为%s；验证 loss 为普通 BCE。" % LOSS)
    if pos_weight is not None:
        logger.write("pos_weight: %s" % pos_weight.tolist())
    logger.write("参数量: %d" % sum(p.numel() for p in model.parameters()))
    logger.write("指标记录: %s" % history_path)
    baseline = evaluate(model, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write)
    logger.write("epoch 0 | auc=%.8f, f1=%.5f" % (baseline["macro_auc"], baseline["macro_f1"]))
    best_auc, best_epoch, best_metrics = float("-inf"), 0, None
    no_improvement = 0
    completed_epochs = 0
    fields = ["epoch", "train_loss", "train_accuracy", "valid_loss", "macro_auc", "macro_f1", "learning_rate", "next_learning_rate"]
    fields += ["auc_%d" % i for i in CATEGORY_IDS] + ["f1_%d" % i for i in CATEGORY_IDS]
    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        model.train()
        total_loss = total_samples = total_correct = total_labels = 0
        learning_rate = optimizer.param_groups[0]["lr"]
        reporter = ProgressReporter("训练 epoch %d/%d（图片）" % (epoch, EPOCHS), len(train_dataset), output=logger.write).start()
        try:
            for x, y, _subjects, _studies in dataloader:
                x = x.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                y = y.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                    logits = model(x)
                    loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("训练损失出现非有限值，已保存模型保持不变。")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM, error_if_nonfinite=not amp_enabled)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(y)
                total_samples += len(y)
                total_labels += y.numel()
                total_correct += ((torch.sigmoid(logits.detach()) >= THRESHOLD) == (y >= 0.5)).sum().item()
                reporter.update(total_samples, "loss: %.5f" % (total_loss / total_samples))
        finally:
            reporter.stop()
        metrics = evaluate(model, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write)
        current_auc = metrics["macro_auc"]
        completed_epochs = epoch
        if math.isfinite(current_auc):
            scheduler.step(current_auc)
        improved = math.isfinite(current_auc) and current_auc > best_auc
        if improved:
            config = {
                "experiment_name": EXPERIMENT_NAME, "architecture": ARCHITECTURE, "stem": STEM,
                "pretrained": False, "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
                "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "num_workers": NUM_WORKERS,
                "dropout": DROPOUT, "threshold": THRESHOLD, "aggregation": "mean",
                "checkpoint_file": MODEL_PATH.name,
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                "epoch_learning_rate": learning_rate, "weight_decay": WEIGHT_DECAY, "loss": LOSS,
                "pos_weight": None if pos_weight is None else pos_weight.tolist(),
                "augmentation": train_dataset.augment, "amp": amp_enabled,
                "gradient_clip_norm": GRADIENT_CLIP_NORM, "seed": SEED,
                "scheduler": {"name": "ReduceLROnPlateau", "factor": 0.5, "patience": 2, "min_lr": 1e-6},
                "early_stopping_patience": EARLY_STOPPING_PATIENCE, "max_epochs": EPOCHS,
                "best_epoch": epoch, "best_macro_auc": current_auc, "best_macro_f1": metrics["macro_f1"],
                "per_class_auc": metrics["per_class_auc"], "per_class_f1": metrics["per_class_f1"],
                "selection_metric": "macro_auc", "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            save_best_checkpoint(model, config)
            best_auc, best_epoch, best_metrics = current_auc, epoch, metrics.copy()
            no_improvement = 0
        else:
            no_improvement += 1
        record = {
            "epoch": epoch, "train_loss": total_loss / total_samples,
            "train_accuracy": total_correct / total_labels, "valid_loss": metrics["loss"],
            "macro_auc": current_auc, "macro_f1": metrics["macro_f1"],
            "learning_rate": learning_rate, "next_learning_rate": optimizer.param_groups[0]["lr"],
        }
        record.update({"auc_%d" % (i + 1): value for i, value in enumerate(metrics["per_class_auc"])})
        record.update({"f1_%d" % (i + 1): value for i, value in enumerate(metrics["per_class_f1"])})
        with history_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(record)
        logger.write("epoch: %d/%d, loss: %.5f, val_loss: %.5f, auc: %.8f, f1: %.5f, lr: %g -> %g, time: %.2fs, early_stop: %d/%d%s" % (
            epoch, EPOCHS, record["train_loss"], metrics["loss"], current_auc, metrics["macro_f1"],
            learning_rate, optimizer.param_groups[0]["lr"], time.time() - started, no_improvement,
            EARLY_STOPPING_PATIENCE, "，已保存最佳模型" if improved else ""))
        logger.write("各类 AUC: %s" % metrics["per_class_auc"])
        if no_improvement >= EARLY_STOPPING_PATIENCE:
            logger.write("验证 AUC 连续%d轮未提高，提前停止。" % no_improvement)
            break
    if best_metrics is None:
        raise RuntimeError("所有训练轮次均无法计算有效 Macro-AUC，未更新最佳模型。")
    logger.write("训练完成 | best_epoch=%d, best_auc=%.8f, best_f1=%.5f" % (best_epoch, best_auc, best_metrics["macro_f1"]))
    logger.write("模型: %s" % MODEL_PATH)
    return {"best_epoch": best_epoch, "best_macro_auc": best_auc, "best_macro_f1": best_metrics["macro_f1"],
            "completed_epochs": completed_epochs, "model_path": MODEL_PATH, "config_path": CONFIG_PATH,
            "record_path": logger.path, "history_path": history_path}


if __name__ == "__main__":
    datasets = create_dataset(DATA_ROOT / "train.csv", DATA_ROOT / "valid.csv", DATA_ROOT / "train", DATA_ROOT / "valid", IMAGE_SIZE, augment=AUGMENT)
    train(*datasets)
