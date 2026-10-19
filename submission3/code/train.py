"""按轮依次训练三个独立模型；各自验证和更新，共存一个 pth 文件。"""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import MODEL_NAMES, ImageModel, create_dataset
from predict import evaluate
from utils import CLASS_NUM, ProgressReporter, TrainingLogger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
TRAIN_CSV = DATA_ROOT / "train.csv"
VALID_CSV = DATA_ROOT / "valid.csv"
TRAIN_IMAGE_DIR = DATA_ROOT / "train"
VALID_IMAGE_DIR = DATA_ROOT / "valid"
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "best_model.pth"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录"

EPOCHS = 3
BATCH_SIZE = 64
IMAGE_SIZE = 160
NUM_WORKERS = 2
LEARNING_RATE = 2e-4
PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True


def _cpu_state(model):
    """来源：本项目自行编写；复制参数到 CPU 以独立保存三个模型的最佳状态。"""

    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _save_checkpoint(checkpoint, model_path):
    """来源：改写 submission2 的临时文件保存方式；一次原子替换统一 pth。"""

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_name(model_path.name + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(model_path)
    finally:
        temporary.unlink(missing_ok=True)


def _positive_weights(train_dataset):
    """来源：本项目自行编写；按官方多标签训练集估计稀有类别的损失权重。"""

    if hasattr(train_dataset, "records"):
        labels = np.stack([record["labels"] for record in train_dataset.records])
    else:                                      # 小型接口测试也使用同一计算
        labels = np.stack([train_dataset[index][1].numpy() for index in range(len(train_dataset))])
    positive = labels.sum(axis=0)
    negative = len(labels) - positive
    weights = np.clip(negative / np.maximum(positive, 1), 1.0, 10.0)
    return torch.tensor(weights, dtype=torch.float32)


def _train_one_epoch(model, dataloader, optimizer, criterion, device, name, epoch,
                     epochs, output):
    """来源：改写课堂 CNN todo3；一个模型训练恰好一轮并定时打印进度。"""

    model.train()
    total_loss = total_correct = total_labels = total_images = 0
    start = time.monotonic()
    reporter = ProgressReporter(
        "训练 epoch %d/%d %s（图片）" % (epoch, epochs, name),
        len(dataloader.dataset), output=output,
    ).start()
    try:
        for images, labels, _subjects, _studies in dataloader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            total_correct += ((torch.sigmoid(logits) >= 0.5) == (labels >= 0.5)).sum().item()
            total_labels += labels.numel()
            total_images += len(images)
            reporter.update(total_images, "loss: %.5f, acc: %.4f" % (
                total_loss / total_images, total_correct / total_labels
            ))
    finally:
        reporter.stop()
    return total_loss / total_images, total_correct / total_labels, time.monotonic() - start


def train_models(train_dataset, valid_dataset, epochs=EPOCHS, batch_size=BATCH_SIZE,
                 num_workers=NUM_WORKERS, model_path=MODEL_PATH, record_dir=RECORD_DIR,
                 model_factory=None, device=None):
    """来源：本项目自行编写；每轮依次训练三个模型，最佳 AUC 只与各自历史比较。"""

    device = device or DEVICE
    model_factory = model_factory or ImageModel
    model_path = Path(model_path)
    logger = TrainingLogger(record_dir)
    torch.manual_seed(0)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
    )
    pos_weight = _positive_weights(train_dataset).to(device)
    logger.write("三模型独立训练开始，device: %s, batch_size: %d, 正类权重: %s" % (
        device, batch_size, [round(float(value), 2) for value in pos_weight]
    ))
    logger.write("训练顺序: %s；各模型仅用自己的 Study 级 Macro-AUC 更新参数。" %
                 " -> ".join(MODEL_NAMES))

    if model_path.is_file():
        try:
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(model_path, map_location="cpu")
        if tuple(checkpoint.get("models", {})) != MODEL_NAMES:
            raise ValueError("pth 中必须包含三个按固定顺序保存的模型。")
        if int(checkpoint.get("image_size", -1)) != IMAGE_SIZE:
            raise ValueError("现有 pth 的 image_size 与当前训练设置不一致。")
        start_epoch = int(checkpoint["completed_round"]) + 1
        logger.write("读取已有统一模型文件，从轮次 %d 继续。" % start_epoch)
    else:
        checkpoint = {"format_version": 1, "image_size": IMAGE_SIZE,
                      "completed_round": 0, "models": {}}
        start_epoch = 1

    models, optimizers = {}, {}
    for index, name in enumerate(MODEL_NAMES):
        torch.manual_seed(index + 1)
        model = model_factory(name).to(device)
        if name in checkpoint["models"]:
            model.load_state_dict(checkpoint["models"][name]["last_state_dict"], strict=True)
        models[name] = model
        optimizers[name] = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        if name not in checkpoint["models"]:
            logger.write("训练前基线验证: %s" % name)
            metrics = evaluate(model, valid_dataset, batch_size, num_workers, device, logger.write)
            checkpoint["models"][name] = {
                "best_state_dict": _cpu_state(model),
                "last_state_dict": _cpu_state(model),
                "best_auc": metrics["macro_auc"] if math.isfinite(metrics["macro_auc"]) else -1.0,
                "best_f1": metrics["macro_f1"],
                "best_epoch": 0,
                "last_epoch": 0,
                "no_improve": 0,
            }
            logger.write("baseline %s: auc=%.8f, f1=%.5f" % (
                name, metrics["macro_auc"], metrics["macro_f1"]
            ))
    _save_checkpoint(checkpoint, model_path)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for epoch in range(start_epoch, int(epochs) + 1):
        for name in MODEL_NAMES:
            entry = checkpoint["models"][name]
            if entry["no_improve"] >= PATIENCE:
                logger.write("epoch: %d/%d, model: %s, 已提前停止" % (epoch, epochs, name))
                continue
            train_loss, train_accuracy, elapsed = _train_one_epoch(
                models[name], train_loader, optimizers[name], criterion,
                device, name, epoch, epochs, logger.write,
            )
            metrics = evaluate(
                models[name], valid_dataset, batch_size, num_workers, device, logger.write
            )
            current_auc = metrics["macro_auc"]
            old_auc = entry["best_auc"]
            improved = math.isfinite(current_auc) and current_auc > old_auc
            if improved:
                entry["best_state_dict"] = _cpu_state(models[name])
                entry["best_auc"] = current_auc
                entry["best_f1"] = metrics["macro_f1"]
                entry["best_epoch"] = epoch
                entry["no_improve"] = 0
            else:
                entry["no_improve"] += 1
            entry["last_state_dict"] = _cpu_state(models[name])
            entry["last_epoch"] = epoch
            logger.write(
                "模型更新判断 %s | 本轮 AUC=%.8f | 自己的历史最佳 AUC=%.8f | %s"
                % (name, current_auc, old_auc, "更新" if improved else "保留")
            )
            logger.write(
                "epoch: %d/%d, model: %s, loss: %.5f, acc: %.4f, val_loss: %.5f, "
                "val_acc: %.4f, auc: %.8f, f1: %.5f, time: %.2fs, best_epoch: %d"
                % (epoch, epochs, name, train_loss, train_accuracy, metrics["loss"],
                   metrics["accuracy"], current_auc, metrics["macro_f1"], elapsed,
                   entry["best_epoch"])
            )
        checkpoint["completed_round"] = epoch
        _save_checkpoint(checkpoint, model_path)
        logger.write("第 %d 轮三个模型处理完成，参数已保存: %s" % (epoch, model_path))
        if all(entry["no_improve"] >= PATIENCE for entry in checkpoint["models"].values()):
            logger.write("三个模型均连续 %d 轮未改善，提前停止。" % PATIENCE)
            break
    return {"model_path": model_path, "record_path": logger.path,
            "completed_round": checkpoint["completed_round"]}


if __name__ == "__main__":
    train_dataset, valid_dataset = create_dataset(
        TRAIN_CSV, VALID_CSV, TRAIN_IMAGE_DIR, VALID_IMAGE_DIR, IMAGE_SIZE
    )
    print("数据准备完成，训练图片: %d，验证图片: %d" % (
        len(train_dataset), len(valid_dataset)
    ), flush=True)
    train_models(train_dataset, valid_dataset)
