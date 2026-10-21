"""课堂 CNN todo3：旧 CNN 热启动、训练前验证、逐轮比较 Study 级 AUROC。"""

import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import ClassroomCNN, ImageDataset
from predict import infer
from utils import ProgressReporter, load_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
MODEL_PATH = SUBMISSION_DIR / "model" / "best_model.pth"
SEED_PATH = SUBMISSION_DIR / "model" / "seed_cnn.pth"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录"

EPOCHS = 30
IMAGE_SIZE = 256
BATCH_SIZE = 64
PATIENCE = 12  # 早停轮次（保留远端 v1.6.1 的设置）
LEARNING_RATE = 1e-4
NUM_WORKERS = 2


class Logger:
    """复用旧项目训练记录习惯；打印同一内容到终端和日志。"""

    def __init__(self, directory):
        """自写：生成独立、可追溯的本次训练记录。"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / ("训练记录_submission2_%s.log" % datetime.now().strftime("%Y%m%d_%H%M%S"))

    def write(self, message):
        """复用旧项目 TrainingLogger；一行同时输出与保存。"""
        print(message, flush=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(str(message) + "\n")


def should_update(current_auc, best_auc):
    """复用旧版 AUC 更新原则：只接受有限且严格更高的 Study 级 Macro-AUROC。"""
    return math.isfinite(float(current_auc)) and float(current_auc) > float(best_auc)


def save_best(model, path, auc, epoch, image_size, mode):
    """自写：原子保存最佳 CNN 参数、训练轮次与对应图像预处理方式。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    checkpoint = {"architecture": "cnn_v2", "state_dict": state, "best_auc": float(auc),
                  "best_epoch": int(epoch), "image_size": int(image_size), "mode": mode}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, output):
    """改写课堂 CNN todo3：一轮 BCE 反向传播，打印进度/损失/准确率。"""
    model.train()
    count = correct = label_count = 0
    loss_sum = 0.0
    reporter = ProgressReporter("训练 epoch %d（图片）" % epoch, len(loader.dataset), output).start()
    try:
        for images, labels, _, _ in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count += len(images)
            loss_sum += loss.item() * len(images)
            correct += ((torch.sigmoid(logits) > 0.5) == (labels > 0.5)).sum().item()
            label_count += labels.numel()
            reporter.update(count, "loss: %.5f, acc: %.4f" % (loss_sum / count, correct / label_count))
    finally:
        reporter.stop()
    return loss_sum / count, correct / label_count


def train(epochs=EPOCHS, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """自写：完整验证旧权重基线，再训练并只在 AUC 提升时更新最佳 PTH。"""
    logger = Logger(RECORD_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    logger.write("训练开始，device: %s, CUDA可用: %s" % (device, torch.cuda.is_available()))
    if device.type != "cuda":
        logger.write("建议用 GPU 训练；CPU 的完整图像解码和 256px 训练会慢。")
    train_records = load_records(DATA_ROOT / "train.csv", DATA_ROOT / "train")
    valid_records = load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid")
    logger.write("数据准备完成，训练图片: %d，验证图片: %d" % (len(train_records), len(valid_records)))
    model = ClassroomCNN().to(device)
    if MODEL_PATH.is_file():
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != "cnn_v2":
            raise ValueError("既有最佳模型类型不匹配")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        baseline_size, baseline_mode = int(checkpoint["image_size"]), checkpoint["mode"]
        logger.write("读取已有最佳模型: %s" % MODEL_PATH)
    else:
        model.load_state_dict(torch.load(SEED_PATH, map_location="cpu", weights_only=True), strict=True)
        baseline_size, baseline_mode = 160, "legacy"
        logger.write("读取内置自有 CNN 权重: %s" % SEED_PATH)
    baseline_data = ImageDataset(valid_records, baseline_size, baseline_mode)
    baseline = infer(model, baseline_data, batch_size, num_workers, device, logger.write)
    best_auc = baseline["macro_auc"]
    if not math.isfinite(best_auc):
        raise ValueError("验证集不能计算 AUC，请检查各类别是否均有正负样本")
    logger.write("训练前基线: AUC=%.8f, F1=%.4f, acc=%.4f, val_loss=%.5f, 可评估类别=%d" %
                 (best_auc, baseline["macro_f1"], baseline["accuracy"], baseline["loss"], baseline["auc_classes"]))
    if not MODEL_PATH.is_file():
        save_best(model, MODEL_PATH, best_auc, 0, baseline_size, baseline_mode)
    train_data = ImageDataset(train_records, image_size, "letterbox", augment=True)
    valid_data = ImageDataset(valid_records, image_size, "letterbox")
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                        persistent_workers=num_workers > 0, pin_memory=device.type == "cuda")
    targets = np.stack([record["labels"] for record in train_records])
    positive = targets.sum(axis=0)
    weights = np.clip(np.sqrt((len(targets) - positive) / np.maximum(positive, 1)), 1, 6)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2,
                                                            min_lr=1e-6)
    logger.write("正类权重: %s; 图片尺寸: %d; 不裁剪" % (np.round(weights, 2).tolist(), image_size))
    unchanged = 0
    for epoch in range(1, int(epochs) + 1):
        started = time.monotonic()
        loss, acc = train_one_epoch(model, loader, optimizer, criterion, device, epoch, logger.write)
        metrics = infer(model, valid_data, batch_size, num_workers, device, logger.write)
        auc = metrics["macro_auc"]
        old = best_auc
        if should_update(auc, best_auc):
            best_auc, unchanged = auc, 0
            save_best(model, MODEL_PATH, best_auc, epoch, image_size, "letterbox")
            decision = "更新最佳模型"
        else:
            unchanged += 1
            decision = "保留旧模型"
        scheduler.step(auc if math.isfinite(auc) else -1)
        logger.write("模型更新判断 | 本轮 AUC=%.8f | 历史最佳 AUC=%.8f | %s" % (auc, old, decision))
        logger.write("epoch: %d/%d, loss: %.5f, acc: %.4f, val_loss: %.5f, val_acc: %.4f, "
                     "auc: %.8f, f1: %.4f, lr: %.7f, time: %.2fs" %
                     (epoch, epochs, loss, acc, metrics["loss"], metrics["accuracy"], auc, metrics["macro_f1"],
                      optimizer.param_groups[0]["lr"], time.monotonic() - started))
        if unchanged >= PATIENCE:
            logger.write("连续 %d 轮 AUC 未提升，提前停止。" % PATIENCE)
            break
    logger.write("训练结束，最佳本地验证 AUC=%.8f，目标0.78%s达到；模型: %s" %
                 (best_auc, "已" if best_auc > 0.78 else "尚未", MODEL_PATH))
    return best_auc


if __name__ == "__main__":
    train()
