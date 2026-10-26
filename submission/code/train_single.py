"""单模型 GPU 训练入口。--check 只检查 GPU；--predict 使用已保存的单模型预测。"""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import settings as cfg
from model import ImageModel, create_dataset
from predict import predict
from train import (CATEGORY_IDS, LABEL_NAMES, batch_size_without_singleton,
                   calculate_pos_weight, create_second_optimizer,
                   load_previous_resnet, load_public_pretrain)
from utils import (ProgressReporter, TrainingLogger, aggregate_study_probabilities,
                   calculate_metrics)


def require_gpu():
    """在读取比赛数据或创建模型前检查 CUDA，禁止静默退回 CPU。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "此入口要求 GPU，但 PyTorch 检测不到可用 CUDA。"
            "请在可访问 NVIDIA GPU 的本机终端执行 nvidia-smi，"
            "并运行 bash train_local.sh --check。"
            "若处于容器或受限会话，需先让该会话能够访问 GPU 设备。"
            "本次未启动训练，也未回退到 CPU。"
        )
    device = torch.device("cuda:0")
    try:
        # 实际执行 CUDA 运算，检查驱动、当前 GPU 架构与 PyTorch 构建是否可用。
        result = (torch.ones(1, device=device) * 2).item()
        torch.cuda.synchronize(device)
        if result != 2:
            raise RuntimeError("CUDA 自检结果异常。")
    except RuntimeError as error:
        raise RuntimeError("CUDA 运算自检失败，请检查当前解释器与 NVIDIA 驱动：%s" % error) from error
    print("Python解释器:", __import__("sys").executable)
    print("PyTorch: %s | CUDA构建: %s" % (torch.__version__, torch.version.cuda))
    print("GPU: %s | 显存: %.2f GB" % (
        torch.cuda.get_device_name(device),
        torch.cuda.get_device_properties(device).total_memory / 1024 ** 3))
    return device


def load_convnext_pretrain(model, path=cfg.CONVNEXT_PRETRAIN_PATH,
                          expected_sha256=cfg.CONVNEXT_PRETRAIN_SHA256, output=print):
    """校验官方自然图像权重，载入骨干及末端 LayerNorm，保留新的十标签头。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("缺少 ConvNeXt-Tiny ImageNet 权重：%s" % path)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest.lower() != expected_sha256.lower():
        raise ValueError("ConvNeXt-Tiny 预训练权重 SHA-256 不符：%s" % path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("ConvNeXt-Tiny 预训练文件不是参数字典。")
    backbone_state = {key: value for key, value in state.items() if not key.startswith("classifier.2.")}
    missing, unexpected = model.backbone.load_state_dict(backbone_state, strict=False)
    if set(missing) != {"classifier.2.1.weight", "classifier.2.1.bias"} or unexpected:
        raise ValueError("ConvNeXt-Tiny 预训练结构不匹配，拒绝使用不完整的骨干权重。")
    output("已校验并载入 ConvNeXt-Tiny ImageNet-1K 权重：%s | SHA-256=%s" % (path, digest))
    return digest


def create_convnext_optimizer(model, *, resume=False):
    """新训练保留原学习率，续训降低至三成以缓解验证集提前回落。"""
    # 预训练末端 LayerNorm 与骨干一起使用小学习率，新十标签线性层单独更新。
    features = list(model.backbone.features.parameters()) + list(model.backbone.classifier[0].parameters())
    scale = 0.3 if resume else 1.0
    return torch.optim.AdamW([
        {"params": features, "lr": cfg.CONVNEXT_FEATURE_LEARNING_RATE * scale},
        {"params": model.backbone.classifier[2].parameters(), "lr": cfg.CONVNEXT_HEAD_LEARNING_RATE * scale},
    ], weight_decay=cfg.WEIGHT_DECAY)


def mixup_batch(images, labels, *, alpha=cfg.MIXUP_ALPHA, probability=cfg.MIXUP_PROBABILITY):
    """本项目新增：仅训练期随机混合完整胸片与十维标签，不裁剪、不接触验证/测试集。"""
    if len(images) < 2 or probability <= 0 or torch.rand(()).item() >= probability:
        return images, labels
    ratio = torch.distributions.Beta(alpha, alpha).sample().item()
    order = torch.randperm(len(images), device=images.device)
    return (ratio * images + (1 - ratio) * images[order],
            ratio * labels + (1 - ratio) * labels[order])


def initialize_model(architecture, device, output=print, *, resume=False):
    """只创建一个网络；续训时直接恢复比赛权重，不再要求原始预训练文件。"""
    if architecture not in {"efficientnet_b0", "resnet18", "convnext_tiny"}:
        raise ValueError("单模型仅支持 efficientnet_b0/resnet18/convnext_tiny。")
    stem = cfg.STEM if architecture == "resnet18" else "standard"
    model = ImageModel(10, cfg.DROPOUT, architecture, stem)
    if architecture == "convnext_tiny":
        digest = None if resume else load_convnext_pretrain(model, output=output)
        initialization = "已有单模型最佳权重" if resume else "ImageNet-1K"
        model.to(device)
        optimizer = create_convnext_optimizer(model, resume=resume)
    elif architecture == "efficientnet_b0":
        digest = None if resume else load_public_pretrain(model, output=output)
        initialization = "已有单模型最佳权重" if resume else "ImageNet-1K"
        model.to(device)
        optimizer = create_second_optimizer(model)
    else:
        warm_started = resume or load_previous_resnet(model, output=output)
        initialization = "已有单模型最佳权重" if resume else ("赛方训练数据的既有模型参数" if warm_started else "随机初始化")
        digest = None
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(),
                                     lr=cfg.LEARNING_RATE if warm_started else cfg.SCRATCH_LEARNING_RATE,
                                     weight_decay=cfg.WEIGHT_DECAY)
    return model, optimizer, initialization, digest


def evaluate_single(model, dataset, device, batch_size, num_workers, output=print):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    subjects, studies, labels, probabilities = [], [], [], []
    total_loss, completed = 0.0, 0
    reporter = ProgressReporter("单模型验证（图片）", len(dataset), output=output).start()
    try:
        with torch.inference_mode():
            for x, y, batch_subjects, batch_studies in loader:
                x = x.to(device, non_blocking=device.type == "cuda")
                y = y.to(device, non_blocking=device.type == "cuda")
                logits = model(x)
                total_loss += criterion(logits, y).item() * len(y)
                labels.append(y.cpu().numpy())
                probabilities.append(logits.sigmoid().cpu().numpy())
                subjects.extend(map(str, batch_subjects))
                studies.extend(map(str, batch_studies))
                completed += len(y)
                reporter.update(completed)
    finally:
        reporter.stop()
    if not completed:
        raise ValueError("验证集不能为空。")
    aggregated = aggregate_study_probabilities(
        subjects, studies, np.concatenate(probabilities), np.concatenate(labels))
    metrics = calculate_metrics(aggregated["labels"], aggregated["probabilities"], cfg.THRESHOLD)
    metrics.update(loss=total_loss / completed, study_count=len(aggregated["study_ids"]))
    return metrics


def save_single_checkpoint(model, config, model_dir):
    """一个 PTH 同时保存权重和配置，原子替换；JSON 仅作可读副本。"""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path, config_path = model_dir / "best_model.pth", model_dir / "config.json"
    model_temp, config_temp = model_dir / "best_model.pth.tmp", model_dir / "config.json.tmp"
    try:
        torch.save({"format_version": "single_v1", "config": config,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, model_temp)
        config_temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        config_temp.replace(config_path)
        model_temp.replace(model_path)
    finally:
        model_temp.unlink(missing_ok=True)
        config_temp.unlink(missing_ok=True)


def read_single_checkpoint(model_path):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != "single_v1":
        raise ValueError("不是当前单模型参数文件：%s" % model_path)
    config = checkpoint.get("config", {})
    if (not isinstance(config, dict) or config.get("architecture") not in {"efficientnet_b0", "resnet18", "convnext_tiny"}
            or config.get("category_ids") != CATEGORY_IDS or config.get("label_names") != LABEL_NAMES
            or not isinstance(checkpoint.get("state_dict"), dict) or not checkpoint["state_dict"]):
        raise ValueError("单模型参数或十类标签配置不完整。")
    return checkpoint


def load_single_predictor(model_path, device):
    checkpoint = read_single_checkpoint(model_path)
    config = checkpoint["config"]
    architecture = config["architecture"]
    model = ImageModel(10, config["dropout"], architecture, config["stem"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return {"models": {architecture: model}, "config": config, "blend_weight": 1.0, "device": device}


def train_single(train_dataset, valid_dataset, device, *, architecture=cfg.SINGLE_ARCHITECTURE,
                 model_dir=cfg.SINGLE_MODEL_DIR, record_dir=cfg.SINGLE_RECORD_DIR, epochs=cfg.EPOCHS):
    torch.set_num_threads(cfg.NUM_THREADS)
    torch.manual_seed(cfg.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.SEED)
        torch.backends.cudnn.benchmark = True
    logger = TrainingLogger(record_dir)
    history_path = logger.path.with_suffix(".csv")
    logger.write("单模型=%s | device=%s | torch=%s | 输入=[batch,3,%d,%d]" % (
        architecture, device, torch.__version__, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE))
    logger.write("数据=%s | train=%d张 | valid=%d张 | 日志=%s" % (
        cfg.DATA_ROOT, len(train_dataset), len(valid_dataset), logger.path))
    if device.type == "cuda":
        logger.write("GPU=%s | CUDA=%s" % (torch.cuda.get_device_name(device), torch.version.cuda))
    model_path = Path(model_dir) / "best_model.pth"
    model, optimizer, initialization, digest = initialize_model(
        architecture, device, logger.write, resume=True) if model_path.exists() else initialize_model(
            architecture, device, logger.write)
    best_auc = -float("inf")
    # 重跑时只与同结构、同输入尺寸、同验证口径的已训练最佳值比较。
    if model_path.exists():
        existing = read_single_checkpoint(model_path)
        saved_config = existing["config"]
        if (saved_config.get("architecture") != architecture or
                saved_config.get("image_size") != cfg.IMAGE_SIZE or
                saved_config.get("stem") != model.stem):
            raise ValueError("已有单模型结构或输入尺寸不匹配，拒绝覆盖。")
        model.load_state_dict(existing["state_dict"], strict=True)
        digest = saved_config.get("pretrain_sha256")
        # 用当前验证集重新计算基线，避免拿不同验证集的历史分数直接比较。
        baseline = evaluate_single(model, valid_dataset, device, cfg.BATCH_SIZE, cfg.NUM_WORKERS, logger.write)
        best_auc = baseline["macro_auc"]
        if not math.isfinite(best_auc):
            raise ValueError("已有单模型在当前验证集上的 AUROC 无效。")
        logger.write("从已保存最佳单模型继续微调，优化器重新初始化；当前验证基线 AUROC=%.8f" % best_auc)
        initialization = "已有单模型最佳权重"
    else:
        # 首轮训练前也记录验证基线；随机新分类头的结果只作参照，不保存为最佳权重。
        baseline = evaluate_single(model, valid_dataset, device, cfg.BATCH_SIZE, cfg.NUM_WORKERS, logger.write)
        logger.write("epoch 0 | 单模型验证 loss=%.5f, AUROC=%.8f, F1=%.5f（仅基线，不保存）" %
                     (baseline["loss"], baseline["macro_auc"], baseline["macro_f1"]))
    batch_size = batch_size_without_singleton(len(train_dataset), cfg.BATCH_SIZE)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg.SEED), num_workers=cfg.NUM_WORKERS,
                        persistent_workers=cfg.NUM_WORKERS > 0, pin_memory=device.type == "cuda")
    pos_weight = calculate_pos_weight(train_dataset, device) if cfg.LOSS == "weighted_bce" else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    amp_enabled = cfg.USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    logger.write("AdamW | 学习率=%s | batch=%d | AMP=%s | 最大轮数=%d | 初始化=%s" % (
        [group["lr"] for group in optimizer.param_groups], batch_size, amp_enabled, epochs, initialization))
    if architecture == "convnext_tiny":
        logger.write("仅训练期 MixUp: alpha=%.2f, 概率=%.2f；验证/预测关闭。" %
                     (cfg.MIXUP_ALPHA, cfg.MIXUP_PROBABILITY))
    logger.write("模型=%s | 每轮指标=%s" % (model_path, history_path))
    no_improvement = 0
    fields = ["epoch", "train_loss", "valid_loss", "macro_auc", "macro_f1", "saved"]
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, completed = 0.0, 0
        reporter = ProgressReporter("单模型训练 epoch %d/%d（图片）" % (epoch, epochs),
                                    len(train_dataset), output=logger.write).start()
        try:
            for x, y, _subjects, _studies in loader:
                x = x.to(device, non_blocking=device.type == "cuda")
                y = y.to(device, non_blocking=device.type == "cuda")
                if architecture == "convnext_tiny":
                    x, y = mixup_batch(x, y)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    raise RuntimeError("训练损失非有限值，停止训练。")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRADIENT_CLIP_NORM,
                                         error_if_nonfinite=not amp_enabled)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(y)
                completed += len(y)
                reporter.update(completed, "loss=%.5f" % (total_loss / completed))
        finally:
            reporter.stop()
        metrics = evaluate_single(model, valid_dataset, device, cfg.BATCH_SIZE, cfg.NUM_WORKERS, logger.write)
        score = metrics["macro_auc"]
        if not math.isfinite(score):
            raise RuntimeError("验证 AUROC 无效，停止训练；未覆盖最佳模型。")
        scheduler.step(score)
        improved = score > best_auc
        if improved:
            config = {
                "experiment_name": "single_" + architecture, "architecture": architecture,
                "stem": model.stem, "dropout": cfg.DROPOUT, "image_size": cfg.IMAGE_SIZE,
                "label_names": LABEL_NAMES, "category_ids": CATEGORY_IDS,
                "checkpoint_file": "best_model.pth", "threshold": cfg.THRESHOLD, "aggregation": "mean",
                "submission_columns": ["Subject_id", "Study_id", "Predict_class", "Probability"],
                "best_epoch": epoch, "best_macro_auc": score, "best_macro_f1": metrics["macro_f1"],
                "per_class_auc": metrics["per_class_auc"], "selection_metric": "study_macro_auc",
                "initialization": initialization, "pretrain_sha256": digest,
                "pretrain_url": (cfg.CONVNEXT_PRETRAIN_URL if architecture == "convnext_tiny"
                                 else cfg.PRETRAIN_URL) if digest else None,
                "optimizer": "AdamW", "learning_rates": [group["lr"] for group in optimizer.param_groups],
                "weight_decay": cfg.WEIGHT_DECAY, "loss": cfg.LOSS,
                "pos_weight": None if pos_weight is None else pos_weight.cpu().tolist(),
                "batch_size": batch_size, "num_workers": cfg.NUM_WORKERS, "num_threads": cfg.NUM_THREADS,
                "augmentation": train_dataset.augment, "amp": amp_enabled, "max_epochs": epochs,
                "mixup_alpha": cfg.MIXUP_ALPHA if architecture == "convnext_tiny" else None,
                "mixup_probability": cfg.MIXUP_PROBABILITY if architecture == "convnext_tiny" else 0.0,
                "seed": cfg.SEED, "early_stopping_patience": cfg.EARLY_STOPPING_PATIENCE,
                "torch_version": str(torch.__version__), "device": str(device),
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            save_single_checkpoint(model, config, model_dir)
            best_auc, no_improvement = score, 0
        else:
            no_improvement += 1
        row = {"epoch": epoch, "train_loss": total_loss / completed, "valid_loss": metrics["loss"],
               "macro_auc": score, "macro_f1": metrics["macro_f1"], "saved": improved}
        with history_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        logger.write("epoch %d/%d | loss=%.5f | val_loss=%.5f | Study AUROC=%.8f | F1=%.5f | %s" % (
            epoch, epochs, row["train_loss"], row["valid_loss"], score, row["macro_f1"],
            "已保存最佳模型" if improved else "保留最佳模型"))
        logger.write("各类 AUC: %s" % metrics["per_class_auc"])
        if no_improvement >= cfg.EARLY_STOPPING_PATIENCE:
            logger.write("验证 AUROC 连续%d轮未提升，提前停止。" % no_improvement)
            break
    logger.write("训练完成 | 最佳 AUROC=%.8f | 模型=%s" % (best_auc, model_path))
    return {"model_path": model_path, "best_macro_auc": best_auc,
            "record_path": logger.path, "history_path": history_path}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查 CUDA，不读取数据或训练")
    mode.add_argument("--predict", action="store_true", help="用已保存的单模型生成 CSV")
    args = parser.parse_args(argv)
    try:
        device = require_gpu()
    except RuntimeError as error:
        parser.exit(1, str(error) + "\n")
    if args.check:
        print("GPU 自检通过；未启动训练。默认单模型:", cfg.SINGLE_ARCHITECTURE)
        return
    if args.predict:
        predictor = load_single_predictor(cfg.SINGLE_MODEL_DIR / "best_model.pth", device)
        predict(cfg.DATA_ROOT / "test.csv", cfg.DATA_ROOT / "test",
                cfg.SINGLE_OUTPUT_CSV, predictor=predictor)
        return
    datasets = create_dataset(cfg.DATA_ROOT / "train.csv", cfg.DATA_ROOT / "valid.csv",
                              cfg.DATA_ROOT / "train", cfg.DATA_ROOT / "valid",
                              cfg.IMAGE_SIZE, augment=cfg.AUGMENT)
    train_single(*datasets, device)


if __name__ == "__main__":
    main()
