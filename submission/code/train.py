"""按轮依次训练五个独立模型；分别保留个人最佳与五模型组合最佳。"""

import math
import time
from pathlib import Path
import json
import io
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import MODEL_NAMES, ImageModel, create_dataset
from predict import evaluate
from utils import ProgressReporter, TrainingLogger, calculate_metrics, majority_vote


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
TRAIN_CSV = DATA_ROOT / "train.csv"
VALID_CSV = DATA_ROOT / "valid.csv"
TRAIN_IMAGE_DIR = DATA_ROOT / "train"
VALID_IMAGE_DIR = DATA_ROOT / "valid"
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "best_model.pth"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录"
ARCHIVE_PATH = PROJECT_ROOT / "三个不用的模型.zip"

EPOCHS = 20
BATCH_SIZE = 64
IMAGE_SIZE = 160
NUM_WORKERS = 2
LEARNING_RATE = 2e-4
PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True


def _cpu_state(model):
    """来源：复用 submission3；复制参数到 CPU 保存独立模型状态。"""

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
            total_correct += ((torch.sigmoid(logits) > 0.5) == (labels >= 0.5)).sum().item()
            total_labels += labels.numel()
            total_images += len(images)
            reporter.update(total_images, "loss: %.5f, acc: %.4f" % (
                total_loss / total_images, total_correct / total_labels
            ))
    finally:
        reporter.stop()
    return total_loss / total_images, total_correct / total_labels, time.monotonic() - start


def _load_pth(path):
    """来源：改写 submission3 权重读取；优先使用安全的 weights_only 模式。"""

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_legacy_member(archive_path, member, kind):
    """来源：本版本新增；从三个旧模型的 ZIP 内直接读取配置或权重。"""

    with zipfile.ZipFile(archive_path) as archive:
        try:
            data = archive.read(member)
        except KeyError as error:
            raise FileNotFoundError("旧模型归档缺少 %s" % member) from error
    if kind == "json":
        return json.loads(data.decode("utf-8"))
    if kind == "pth":
        return _load_pth(io.BytesIO(data))
    raise ValueError("不支持的归档文件类型: %s" % kind)


def _warm_start_models(models, logger):
    """来源：本版本改写；从归档 ZIP 热启动四个旧模型，RegNet 随机初始化。"""

    if not ARCHIVE_PATH.is_file():
        logger.write("未找到旧模型归档，前四个模型从随机参数开始: %s" % ARCHIVE_PATH)
        logger.write("regnet_y_400mf 从随机参数开始，不加载外部预训练权重。")
        return
    config = _load_legacy_member(ARCHIVE_PATH, "submission/model/config.json", "json")
    if config.get("architecture") != "cnn_v2" or int(config.get("image_size", -1)) != IMAGE_SIZE:
        raise ValueError("旧 CNN 必须是 image_size=%d 的 cnn_v2。" % IMAGE_SIZE)
    old_cnn = _load_legacy_member(ARCHIVE_PATH, "submission/model/best_model.pth", "pth")
    models["cnn_v2"].backbone.load_state_dict(old_cnn, strict=True)
    logger.write("热启动 cnn_v2: %s 内的 submission/model/best_model.pth" % ARCHIVE_PATH)
    paper_names = MODEL_NAMES[1:4]
    source = _load_legacy_member(ARCHIVE_PATH, "submission3/model/best_model.pth", "pth")
    if int(source.get("image_size", -1)) != IMAGE_SIZE or tuple(source.get("models", {})) != paper_names:
        raise ValueError("归档中 submission3 权重的模型顺序或图像尺寸不匹配。")
    for name in paper_names:
        models[name].load_state_dict(source["models"][name]["best_state_dict"], strict=True)
        logger.write("热启动 %s: %s 内的 submission3/model/best_model.pth" % (name, ARCHIVE_PATH))
    logger.write("regnet_y_400mf 从随机参数开始，不加载外部预训练权重。")


def update_individual_best(entry, model, metrics, epoch):
    """来源：改写 submission3 的逐模型 AUC 更新；只更改该模型的个人最佳。"""

    auc = float(metrics["macro_auc"])
    improved = math.isfinite(auc) and auc > float(entry["best_auc"])
    if improved:
        entry["best_state_dict"] = _cpu_state(model)
        entry["best_auc"] = auc
        entry["best_f1"] = float(metrics["macro_f1"])
        entry["best_epoch"] = int(epoch)
        entry["no_improve"] = 0
    else:
        entry["no_improve"] = int(entry.get("no_improve", 0)) + 1
    return improved


def update_ensemble_best(checkpoint, models, auc, epoch):
    """来源：本版本新增；首个训练完成组合或 AUC 更优时保存五模型当前参数。"""

    auc = float(auc)
    first_trained = int(epoch) > 0 and int(checkpoint["ensemble_best_epoch"]) == 0
    improved = math.isfinite(auc) and (
        first_trained or auc > float(checkpoint["ensemble_best_auc"])
    )
    if improved:
        checkpoint["ensemble_best_states"] = {
            name: _cpu_state(model) for name, model in models.items()
        }
        checkpoint["ensemble_best_auc"] = auc
        checkpoint["ensemble_best_epoch"] = int(epoch)
    return improved


def _pack_validation(metrics):
    """来源：本版本新增；缓存 Study 级验证概率以支持断点恢复和整组 AUC。"""

    return {
        "subject_ids": list(metrics["subject_ids"]),
        "study_ids": list(metrics["study_ids"]),
        "labels": torch.from_numpy(np.asarray(metrics["labels"], dtype=np.float32)),
        "probabilities": torch.from_numpy(np.asarray(metrics["probabilities"], dtype=np.float32)),
    }


def _combined_metrics(validations):
    """来源：本版本新增；按同一 Study 的五组独立概率计算三票 Macro-AUROC。"""

    first = validations[MODEL_NAMES[0]]
    probabilities = []
    for name in MODEL_NAMES:
        current = validations[name]
        if current["subject_ids"] != first["subject_ids"] or current["study_ids"] != first["study_ids"]:
            raise RuntimeError("五个模型的验证 Study 顺序不一致。")
        if not torch.equal(current["labels"], first["labels"]):
            raise RuntimeError("五个模型的验证标签不一致。")
        probabilities.append(current["probabilities"].numpy())
    return calculate_metrics(first["labels"].numpy(), majority_vote(probabilities))


def train_models(train_dataset, valid_dataset, epochs=EPOCHS, batch_size=BATCH_SIZE,
                 num_workers=NUM_WORKERS, model_path=MODEL_PATH, record_dir=RECORD_DIR,
                 model_factory=None, device=None, warm_start=True):
    """来源：改写 submission3 轮流训练；增加课堂 CNN、RegNet 和整组 AUC 更新。"""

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
    logger.write("五模型独立训练开始，device: %s, CUDA可用: %s, batch_size: %d" %
                 (device, torch.cuda.is_available(), batch_size))
    if device.type != "cuda":
        logger.write("建议使用 GPU 训练；当前 CPU 会显著增加五模型训练时间。")
    logger.write("训练顺序: %s；每个模型只与自己的最佳 AUC 比较。" % " -> ".join(MODEL_NAMES))
    logger.write("正类权重: %s" % [round(float(value), 2) for value in pos_weight])

    if model_path.is_file():
        checkpoint = _load_pth(model_path)
        if tuple(checkpoint.get("model_names", ())) != MODEL_NAMES:
            raise ValueError("现有 PTH 的五模型顺序不匹配。")
        if int(checkpoint.get("image_size", -1)) != IMAGE_SIZE:
            raise ValueError("现有 PTH 的图像尺寸不匹配。")
        logger.write("读取当前 submission 统一 PTH；Adam 动量不保存，续训时重新初始化。")
    else:
        checkpoint = None

    models, optimizers = {}, {}
    for index, name in enumerate(MODEL_NAMES):
        torch.manual_seed(index + 1)
        model = model_factory(name).to(device)
        if checkpoint is not None:
            model.load_state_dict(checkpoint["models"][name]["last_state_dict"], strict=True)
        models[name] = model
        optimizers[name] = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    if checkpoint is None:
        if warm_start:
            _warm_start_models(models, logger)
        else:
            logger.write("测试模式：五个模型均从随机参数开始。")
        checkpoint = {
            "format_version": 1, "image_size": IMAGE_SIZE, "model_names": MODEL_NAMES,
            "completed_round": 0, "next_model_index": 0, "models": {
                name: {
                    "best_state_dict": _cpu_state(models[name]),
                    "last_state_dict": _cpu_state(models[name]),
                    "best_auc": -1.0, "best_f1": float("nan"),
                    "best_epoch": 0, "last_epoch": 0, "no_improve": 0,
                } for name in MODEL_NAMES
            },
            "baseline_complete": False, "baseline_next_model_index": 0,
            "baseline_validation": {},
            "pending_validation": {}, "ensemble_best_auc": -1.0,
            "ensemble_best_epoch": 0, "ensemble_best_states": {},
        }
    if not checkpoint.get("baseline_complete", True):
        baseline = checkpoint["baseline_validation"]
        for index, name in enumerate(MODEL_NAMES):
            if index < checkpoint["baseline_next_model_index"]:
                continue
            logger.write("训练前基线验证: %s" % name)
            metrics = evaluate(models[name], valid_dataset, batch_size, num_workers,
                               device, logger.write)
            entry = checkpoint["models"][name]
            entry["best_auc"] = metrics["macro_auc"] if math.isfinite(metrics["macro_auc"]) else -1.0
            entry["best_f1"] = metrics["macro_f1"]
            baseline[name] = _pack_validation(metrics)
            checkpoint["baseline_next_model_index"] = index + 1
            _save_checkpoint(checkpoint, model_path)
            logger.write("baseline %s: auc=%.8f, f1=%.5f, acc=%.4f" %
                         (name, metrics["macro_auc"], metrics["macro_f1"], metrics["accuracy"]))
        combined = _combined_metrics(baseline)
        checkpoint["ensemble_best_auc"] = (
            combined["macro_auc"] if math.isfinite(combined["macro_auc"]) else -1.0
        )
        checkpoint["ensemble_baseline_auc"] = checkpoint["ensemble_best_auc"]
        checkpoint["ensemble_best_states"] = {
            name: _cpu_state(models[name]) for name in MODEL_NAMES
        }
        checkpoint["baseline_complete"] = True
        checkpoint["baseline_validation"] = {}
        logger.write("组合基线 AUC=%.8f, F1=%.5f" %
                     (combined["macro_auc"], combined["macro_f1"]))
        _save_checkpoint(checkpoint, model_path)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for epoch in range(int(checkpoint["completed_round"]) + 1, int(epochs) + 1):
        validations = checkpoint["pending_validation"]
        first_index = int(checkpoint["next_model_index"])
        if first_index:
            logger.write("恢复第 %d 轮，从第 %d 个模型继续。" % (epoch, first_index + 1))
        for index, name in enumerate(MODEL_NAMES):
            if index < first_index:
                continue
            entry = checkpoint["models"][name]
            if entry["no_improve"] >= PATIENCE:
                logger.write("epoch: %d/%d, model: %s, 已停止训练，仍进行完整验证" %
                             (epoch, epochs, name))
                train_loss = train_accuracy = float("nan")
                elapsed = 0.0
            else:
                train_loss, train_accuracy, elapsed = _train_one_epoch(
                    models[name], train_loader, optimizers[name], criterion,
                    device, name, epoch, epochs, logger.write,
                )
                entry["last_epoch"] = epoch
            metrics = evaluate(models[name], valid_dataset, batch_size, num_workers,
                               device, logger.write)
            old_auc = entry["best_auc"]
            improved = update_individual_best(entry, models[name], metrics, epoch)
            entry["last_state_dict"] = _cpu_state(models[name])
            validations[name] = _pack_validation(metrics)
            checkpoint["next_model_index"] = index + 1
            _save_checkpoint(checkpoint, model_path)
            logger.write("模型更新判断 %s | 本轮 AUC=%.8f | 自己的历史最佳 AUC=%.8f | %s" %
                         (name, metrics["macro_auc"], old_auc, "更新" if improved else "保留"))
            logger.write(
                "epoch: %d/%d, model: %s, loss: %.5f, acc: %.4f, val_loss: %.5f, "
                "val_acc: %.4f, auc: %.8f, f1: %.5f, time: %.2fs, best_epoch: %d"
                % (epoch, epochs, name, train_loss, train_accuracy, metrics["loss"],
                   metrics["accuracy"], metrics["macro_auc"], metrics["macro_f1"],
                   elapsed, entry["best_epoch"])
            )

        combined = _combined_metrics(validations)
        old_auc = checkpoint["ensemble_best_auc"]
        first_trained = checkpoint["ensemble_best_epoch"] == 0
        improved = update_ensemble_best(checkpoint, models, combined["macro_auc"], epoch)
        decision = ("首轮可提交组合" if first_trained and improved else
                    "五模型整组更新" if improved else "保留")
        logger.write("组合更新判断 | 本轮 AUC=%.8f | 历史最佳 AUC=%.8f | %s" %
                     (combined["macro_auc"], old_auc, decision))
        logger.write("组合验证: epoch %d/%d, AUC=%.8f, F1=%.5f, acc=%.4f" %
                     (epoch, epochs, combined["macro_auc"], combined["macro_f1"],
                      combined["accuracy"]))
        checkpoint["completed_round"] = epoch
        checkpoint["next_model_index"] = 0
        checkpoint["pending_validation"] = {}
        _save_checkpoint(checkpoint, model_path)
        logger.write("第 %d 轮五个模型处理完成，统一参数已保存: %s" % (epoch, model_path))
        if all(checkpoint["models"][name]["no_improve"] >= PATIENCE for name in MODEL_NAMES):
            logger.write("五个模型均连续 %d 轮未改善，提前停止。" % PATIENCE)
            break
    return {"model_path": model_path, "record_path": logger.path,
            "completed_round": checkpoint["completed_round"]}


if __name__ == "__main__":
    print("推荐使用 GPU 训练；当前设备: %s, CUDA可用: %s" %
          (DEVICE, torch.cuda.is_available()), flush=True)
    train_dataset, valid_dataset = create_dataset(
        TRAIN_CSV, VALID_CSV, TRAIN_IMAGE_DIR, VALID_IMAGE_DIR, IMAGE_SIZE
    )
    print("数据准备完成，训练图片: %d，验证图片: %d" %
          (len(train_dataset), len(valid_dataset)), flush=True)
    train_models(train_dataset, valid_dataset)
