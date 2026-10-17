"""
案例:
    使用课堂 CNN 训练胸部 X 光多标签分类模型。

本文件只保留课堂 CNN 的 todo3：train.py 只训练、验证和保存更优模型；
每轮调用 predict.py 的 evaluate()，不预测官方测试集，也不生成 submission.csv。
"""

# 导包
import json                                     # 保存重建模型需要的配置
import math                                     # 判断 Macro-AUC 是否有效
import time                                     # 时间模块
from datetime import datetime                   # 记录训练完成时间
from pathlib import Path                        # 固定数据、模型和记录路径

import torch                                    # PyTorch 框架
import torch.nn as nn                           # neural network，封装损失函数
import torch.optim as optim                     # 优化器
from torch.utils.data import DataLoader         # 数据加载器

from model import create_dataset, create_model
from predict import evaluate                    # 复用 todo4 验证函数
from utils import CLASS_NUM, ProgressReporter, TrainingLogger


# 1. 从 train.py 所在位置回到项目根目录，再定位官方训练集和验证集。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
TRAIN_CSV = DATA_ROOT / "train.csv"
VALID_CSV = DATA_ROOT / "valid.csv"
TRAIN_IMAGE_DIR = DATA_ROOT / "train"
VALID_IMAGE_DIR = DATA_ROOT / "valid"

# 2. 规程固定十类，顺序与 Predict_class 的 1-10 完全一致。
LABEL_NAMES = [
    "Enlarged Cardiomediastinum",
    "Pneumothorax",
    "Consolidation",
    "Pneumonia",
    "Edema",
    "Cardiomegaly",
    "Atelectasis",
    "Lung Opacity",
    "Pleural Effusion",
    "No Finding",
]
CATEGORY_IDS = list(range(1, CLASS_NUM + 1))

# 3. 优化后的训练参数；轮数上限不增加，连续5轮无改善时提前结束。
ARCHITECTURE = "cnn_v2"
BATCH_SIZE = 32
IMAGE_SIZE = 160
NUM_WORKERS = 2
EPOCHS = 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
THRESHOLD = 0.5
GRADIENT_CLIP_NORM = 5.0
EARLY_STOPPING_PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True        # 固定尺寸卷积自动选择快速算法

# 4. 模型与训练记录只保存到用户指定的项目位置。
MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_PATH = MODEL_DIR / "best_model.pth"
CONFIG_PATH = MODEL_DIR / "config.json"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录"


def is_better_model(current_auc, current_f1, reference_auc, reference_f1):
    """来源：本项目自行编写；先比较官方主指标AUC，完全相同时再比较F1。"""

    if not math.isfinite(current_auc):
        return False
    if not math.isfinite(reference_auc):
        return True
    if current_auc > reference_auc and not math.isclose(
        current_auc, reference_auc, rel_tol=0.0, abs_tol=1e-12
    ):
        return True
    return math.isclose(
        current_auc, reference_auc, rel_tol=0.0, abs_tol=1e-12
    ) and current_f1 > reference_f1


def calculate_pos_weight(train_dataset, device=DEVICE):
    """来源：本项目自行编写；用平方根负正比温和补偿十类样本不均衡。"""

    # 修改①：直接统计本次实际训练记录，不把验证集或测试集信息带入损失函数。
    targets = torch.stack([
        torch.as_tensor(record["labels"], dtype=torch.float32)
        for record in train_dataset.records
    ])
    positive_count = targets.sum(dim=0)
    negative_count = len(targets) - positive_count
    if (positive_count <= 0).any() or (negative_count <= 0).any():
        raise ValueError("训练集每个类别必须同时包含正样本和负样本。")

    # 修改②：不用最高约33倍的完整负正比，平方根权重降低训练震荡风险。
    return torch.sqrt(negative_count / positive_count).to(device)


def save_checkpoint(model, config_data):
    """来源：本项目自行编写；校验临时参数后成对替换模型与配置。"""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_temp_path = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
    config_temp_path = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
    model_backup_path = MODEL_PATH.with_name(MODEL_PATH.name + ".backup")
    config_backup_path = CONFIG_PATH.with_name(CONFIG_PATH.name + ".backup")

    try:
        torch.save(model.state_dict(), model_temp_path)
        with config_temp_path.open("w", encoding="utf-8") as file:
            json.dump(config_data, file, ensure_ascii=False, indent=2)

        try:
            saved_state = torch.load(model_temp_path, map_location="cpu", weights_only=True)
        except TypeError:                        # 兼容旧版 PyTorch，仅用于本地检查
            saved_state = torch.load(model_temp_path, map_location="cpu")
        if set(saved_state) != set(model.state_dict()):
            raise RuntimeError("临时模型参数不完整，保留原有 best_model.pth。")

        if model_backup_path.exists() or config_backup_path.exists():
            raise RuntimeError("发现上次未清理的模型备份文件，请先检查 submission/model。")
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


# todo 3. 模型训练。
def train(train_dataset, valid_dataset, output_dim=CLASS_NUM):
    """来源：改写课堂 CNN todo3；加入不均衡损失、调度、早停和历史模型保护。"""

    # 修改①：复用优化 ANN，固定随机数种子，方便比较每次参数调整。
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    # 1. 创建数据加载器和优化后的 cnn_v2。
    dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        persistent_workers=NUM_WORKERS > 0,
        pin_memory=DEVICE.type == "cuda",
    )
    model = create_model(ARCHITECTURE, output_dim, DROPOUT).to(DEVICE)

    # 2. 修改②：按训练集类别频率加权，避免稀有类别梯度长期被多数负样本压低。
    pos_weight = calculate_pos_weight(train_dataset, DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 3. 修改③：AdamW增加权重衰减；验证AUC停滞时自动降低学习率。
    optimizer = optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    # 4. 建立本次训练日志；每条终端输出同步保留到说明文档/训练记录。
    logger = TrainingLogger(RECORD_DIR)
    logger.write("胸部X光多标签分类训练开始")
    logger.write("device: %s, architecture: %s" % (DEVICE, ARCHITECTURE))
    logger.write(
        "train_images: %d, valid_images: %d, batch_size: %d, batches_per_epoch: %d, "
        "workers: %d, max_epochs: %d, lr: %s, early_stop: %d"
        % (
            len(train_dataset), len(valid_dataset), BATCH_SIZE, len(dataloader),
            NUM_WORKERS, EPOCHS, LEARNING_RATE, EARLY_STOPPING_PATIENCE,
        )
    )
    logger.write("pos_weight: %s" % [round(value, 4) for value in pos_weight.tolist()])
    # 修改⑤：把十类阳性数量和多标签图片数量打印出来，直接证明分号后的标签没有丢失。
    positive_counts = [
        sum(int(record["labels"][index]) for record in train_dataset.records)
        for index in range(output_dim)
    ]
    multi_label_count = sum(
        int(sum(record["labels"]) > 1) for record in train_dataset.records
    )
    logger.write(
        "训练集标签统计 | 多标签图片: %d | 各类阳性图片: %s"
        % (
            multi_label_count,
            ", ".join(
                "%d=%d" % (index + 1, count)
                for index, count in enumerate(positive_counts)
            ),
        )
    )
    logger.write("训练记录: %s" % logger.path)
    logger.write(
        "参数更新规则: 加权BCEWithLogitsLoss -> loss.backward() -> 梯度裁剪 -> AdamW.step()；"
        "验证集只负责评价，不参与反向传播。"
    )
    logger.write(
        "模型更新规则: 先比较Study级Macro-AUC；AUC完全相同时再比较Macro-F1；"
        "本轮没有超过磁盘中现有模型时绝不覆盖。"
    )

    # 5. 训练开始前验证磁盘中当前模型；没有旧模型时才验证随机初始化的新模型。
    reference_epoch = 0
    if MODEL_PATH.is_file() != CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "best_model.pth 与 config.json 必须成对存在；请恢复缺失文件后再训练，"
            "防止误覆盖仍然有效的历史模型。"
        )
    if MODEL_PATH.is_file() and CONFIG_PATH.is_file():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            old_config = json.load(file)
        old_architecture = str(old_config.get("architecture", "cnn_v1"))
        old_model = create_model(
            old_architecture,
            output_dim,
            float(old_config.get("dropout", 0.5)),
        ).to(DEVICE)
        try:
            old_state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        except TypeError:                        # 兼容旧版 PyTorch，仅用于本地检查
            old_state = torch.load(MODEL_PATH, map_location=DEVICE)
        old_model.load_state_dict(old_state)
        logger.write("训练前验证当前已保存模型（%s）" % old_architecture)
        reference_metrics = evaluate(
            old_model, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write
        )
        reference_epoch = int(old_config.get("best_epoch", 0))
        del old_model
    else:
        logger.write("没有历史参数，训练前验证随机初始化 cnn_v2（epoch 0）")
        reference_metrics = evaluate(
            model, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write
        )

    reference_auc = reference_metrics["macro_auc"]
    reference_f1 = reference_metrics["calibrated_macro_f1"]
    baseline_auc, baseline_f1 = reference_auc, reference_f1
    baseline_f1_before_calibration = reference_metrics["macro_f1"]
    logger.write(
        "当前模型基线 | epoch=%d, val_loss=%.5f, val_acc=%.4f, auc=%.8f, f1=%.5f"
        % (
            reference_epoch,
            reference_metrics["loss"],
            reference_metrics["accuracy"],
            reference_auc,
            reference_f1,
        )
    )

    # 6. 当前训练趋势与磁盘最佳模型分开记录，避免新结构尚未追平时被提前误判。
    run_best_auc, run_best_f1, run_best_epoch = float("-inf"), float("-inf"), 0
    no_improvement_count = 0
    checkpoint_updated = False
    finite_epoch_auc_found = False
    completed_epochs = 0

    for epoch_idx in range(EPOCHS):
        # 6.1 记录总损失、标签判断数、正确数和开始时间。
        total_loss, total_samples, total_labels, total_correct = 0.0, 0, 0, 0
        start = time.time()
        reporter = ProgressReporter(
            "训练 epoch %d/%d（图片）" % (epoch_idx + 1, EPOCHS),
            len(train_dataset),
            output=logger.write,
        ).start()

        # 6.2 遍历数据加载器，完成课堂 CNN 的前向、反向和参数更新。
        try:
            for batch_idx, (x, y, _subject_ids, _study_ids) in enumerate(dataloader, start=1):
                model.train()
                x = x.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                y = y.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                y_pred = model(x)
                loss = criterion(y_pred, y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # 修改④：只作梯度异常保险，不把梯度裁剪当作直接提分手段。
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()

                prediction = torch.sigmoid(y_pred) >= THRESHOLD
                total_correct += (prediction == (y >= 0.5)).sum().item()
                total_loss += loss.item() * len(y)
                total_samples += len(y)
                total_labels += y.numel()
                reporter.update(
                    total_samples,
                    "batch: %d/%d, loss: %.5f, acc: %.4f"
                    % (
                        batch_idx,
                        len(dataloader),
                        total_loss / total_samples,
                        total_correct / total_labels,
                    ),
                )
        finally:
            reporter.stop()

        # 6.3 每轮验证当前内存模型，主指标只使用 Study 级 Macro-AUC。
        metrics = evaluate(
            model, valid_dataset, BATCH_SIZE, DEVICE, THRESHOLD, logger.write
        )
        completed_epochs = epoch_idx + 1
        current_auc = metrics["macro_auc"]
        current_f1 = metrics["calibrated_macro_f1"]
        finite_epoch_auc_found = finite_epoch_auc_found or math.isfinite(current_auc)
        if math.isfinite(current_auc):
            scheduler.step(current_auc)

        # 6.4 当前训练连续5轮自身不改善才早停；不受旧模型分数高低干扰。
        run_improved = is_better_model(
            current_auc, current_f1, run_best_auc, run_best_f1
        )
        if run_improved:
            run_best_auc, run_best_f1 = current_auc, current_f1
            run_best_epoch = completed_epochs
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # 6.5 保存前保留参照数据，并明确打印是否覆盖及其唯一依据。
        compared_epoch = reference_epoch
        compared_metrics = reference_metrics.copy()
        compared_auc, compared_f1 = reference_auc, reference_f1
        global_improved = is_better_model(
            current_auc, current_f1, reference_auc, reference_f1
        )
        if global_improved:
            config_data = {
                "architecture": ARCHITECTURE,
                "label_names": LABEL_NAMES,
                "category_ids": CATEGORY_IDS,
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "dropout": DROPOUT,
                "threshold": THRESHOLD,
                "calibration_thresholds": metrics["calibration_thresholds"],
                "calibration_source": "official_valid_split",
                "calibration_method": "piecewise_linear_threshold_to_0.5",
                "aggregation": "mean",
                "checkpoint_file": MODEL_PATH.name,
                "submission_columns": [
                    "Subject_id", "Study_id", "Predict_class", "Probability"
                ],
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "gradient_clip_norm": GRADIENT_CLIP_NORM,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "pos_weight": [float(value) for value in pos_weight.tolist()],
                "best_epoch": completed_epochs,
                "best_macro_auc": current_auc,
                "best_macro_f1": current_f1,
                "best_macro_f1_before_calibration": metrics["macro_f1"],
                "baseline_macro_auc": baseline_auc if math.isfinite(baseline_auc) else None,
                "baseline_macro_f1": baseline_f1,
                "baseline_macro_f1_before_calibration": baseline_f1_before_calibration,
                "selection_metric": "macro_auc_then_calibrated_macro_f1",
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            save_checkpoint(model, config_data)
            reference_auc, reference_f1 = current_auc, current_f1
            reference_epoch, reference_metrics = completed_epochs, metrics.copy()
            checkpoint_updated = True

        auc_change = (
            current_auc - compared_auc
            if math.isfinite(current_auc) and math.isfinite(compared_auc)
            else float("nan")
        )
        logger.write(
            "模型保存判断 | 本轮验证: val_loss=%.5f, val_acc=%.4f, auc=%.8f, f1=%.5f | "
            "当前已保存模型: epoch=%d, val_loss=%.5f, val_acc=%.4f, auc=%.8f, f1=%.5f | "
            "决定依据: Macro-AUC优先、相同时比较Macro-F1, AUC差值=%+.8f | 决定: %s"
            % (
                metrics["loss"], metrics["accuracy"], current_auc, current_f1,
                compared_epoch, compared_metrics["loss"], compared_metrics["accuracy"],
                compared_auc, compared_f1, auc_change,
                "更新 best_model.pth" if global_improved else "不更新 best_model.pth",
            )
        )
        logger.write(
            "epoch: %d/%d, loss: %.5f, acc: %.4f, val_loss: %.5f, val_acc: %.4f, "
            "auc: %.5f, f1: %.5f, lr: %.7f, time: %.2fs, run_best_epoch: %d, "
            "early_stop: %d/%d%s"
            % (
                completed_epochs, EPOCHS, total_loss / total_samples,
                total_correct / total_labels, metrics["loss"], metrics["accuracy"],
                current_auc, current_f1, optimizer.param_groups[0]["lr"],
                time.time() - start, run_best_epoch, no_improvement_count,
                EARLY_STOPPING_PATIENCE,
                "，已保存最佳模型" if global_improved else "",
            )
        )

        if no_improvement_count >= EARLY_STOPPING_PATIENCE:
            logger.write(
                "提前停止：当前训练已连续%d轮未改善，训练轮数保持上限%d不变。"
                % (EARLY_STOPPING_PATIENCE, EPOCHS)
            )
            break

    # 7. 所有训练轮次都无法计算 AUC 时，不能作出可靠模型选择。
    if not finite_epoch_auc_found:
        raise RuntimeError("所有训练轮次都无法计算 Macro-AUC，请检查标签。")

    if checkpoint_updated:
        logger.write(
            "训练完成，执行轮数: %d, 已保存模型epoch: %d, best_auc: %.8f, best_f1: %.5f"
            % (completed_epochs, reference_epoch, reference_auc, reference_f1)
        )
        logger.write("模型参数: %s" % MODEL_PATH)
    else:
        logger.write(
            "训练完成，执行轮数: %d；本次模型未超过原模型，原best_model.pth保持不变。"
            % completed_epochs
        )

    return {
        "best_epoch": reference_epoch,
        "best_macro_auc": reference_auc,
        "best_macro_f1": reference_f1,
        "run_best_epoch": run_best_epoch,
        "run_best_macro_auc": run_best_auc,
        "completed_epochs": completed_epochs,
        "checkpoint_updated": checkpoint_updated,
        "model_path": MODEL_PATH,
        "config_path": CONFIG_PATH,
        "record_path": logger.path,
    }


# 测试入口：只负责训练和官方验证，不写测试集答案。
if __name__ == "__main__":
    train_dataset, valid_dataset = create_dataset(
        TRAIN_CSV,
        VALID_CSV,
        TRAIN_IMAGE_DIR,
        VALID_IMAGE_DIR,
        IMAGE_SIZE,
    )
    print(
        "数据准备完成，训练图片: %d，验证图片: %d"
        % (len(train_dataset), len(valid_dataset)),
        flush=True,
    )
    train(train_dataset, valid_dataset, output_dim=CLASS_NUM)
