"""
案例:
    使用课堂 CNN 训练胸部 X 光多标签分类模型。

本文件只保留课堂 CNN 的 todo3：直接运行 train.py 后，使用官方训练集训练，
每轮调用 predict.py 的 evaluate() 验证，并保存 Macro-AUC 最好的模型参数。
train.py 不预测官方测试集，也不生成 submission.csv。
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

from model import ImageModel, create_dataset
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

# 3. 训练参数：ResNet-18 在 deepStudy 的 CPU 环境下用大批量减少小批调度开销。
BATCH_SIZE = 64
IMAGE_SIZE = 160
NUM_WORKERS = 2
EPOCHS = 30
# 修改：批量由16扩大4倍，学习率同步扩大4倍，保持每轮参数更新强度。
LEARNING_RATE = 4e-4
DROPOUT = 0.5
THRESHOLD = 0.5
EARLY_STOPPING_PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True          # 固定尺寸卷积在显卡上自动选择快速算法

# 4. 模型与训练记录只保存到用户指定的项目位置。
MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_PATH = MODEL_DIR / "best_model.pth"
CONFIG_PATH = MODEL_DIR / "config.json"
RECORD_DIR = PROJECT_ROOT / "说明文档" / "训练记录"


# 5. 判断验证集连续多少轮没有提升后应提前停止。
def should_stop_early(epochs_without_improvement, patience=EARLY_STOPPING_PATIENCE):
    """来源：本项目自行编写；达到耐心轮数时停止，避免继续无效训练。"""

    epochs_without_improvement = int(epochs_without_improvement)
    patience = int(patience)
    if epochs_without_improvement < 0 or patience <= 0:
        raise ValueError("提前停止计数必须非负，耐心轮数必须大于0。")
    return epochs_without_improvement >= patience


# 6. 读取磁盘中已经训练好的最佳模型，作为本次训练的比较参照。
def load_reference_checkpoint(
    model_path=MODEL_PATH,
    config_path=CONFIG_PATH,
    output_dim=CLASS_NUM,
    device=DEVICE,
):
    """来源：本项目自行编写；成对加载现有模型和配置，防止新训练覆盖更好的参数。"""

    # 1. 模型和配置必须同时存在；都不存在表示第一次训练。
    model_path, config_path = Path(model_path), Path(config_path)
    model_exists, config_exists = model_path.is_file(), config_path.is_file()
    if model_exists != config_exists:
        raise FileNotFoundError("best_model.pth 与 config.json 必须同时存在或同时不存在。")
    if not model_exists:
        return None, None

    # 2. 检查配置，避免把其他结构或其他标签顺序的参数载入 ResNet-18。
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    architecture = config.get("architecture", "resnet18")  # 兼容旧版配置
    if architecture != "resnet18":
        raise ValueError("现有模型结构不是 resnet18: %s" % architecture)
    if list(config.get("category_ids") or []) != CATEGORY_IDS:
        raise ValueError("现有 config.json 的类别顺序不是固定的1-10。")

    # 3. 严格加载全部参数；缺少、多出或形状不符都会立即报错。
    reference_model = ImageModel(
        output_dim,
        float(config.get("dropout", DROPOUT)),
    ).to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:                            # 兼容旧版 PyTorch，仅便于本地检查
        state_dict = torch.load(model_path, map_location=device)
    reference_model.load_state_dict(state_dict, strict=True)
    return reference_model, config


# todo 3. 模型训练。
def train(train_dataset, valid_dataset, output_dim=CLASS_NUM):
    """来源：改写复用 `day07/01_CNN案例_图像分类.py` todo3；加入每轮官方验证和最佳模型保存。"""

    # 修改①：复用优化 ANN，固定随机数种子，方便比较每次参数调整。
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    # 1. 创建数据加载器。
    dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,               # 修改：两个进程并行解码图片
        persistent_workers=NUM_WORKERS > 0,
        pin_memory=DEVICE.type == "cuda",
    )

    # 2. 创建模型对象。
    model = ImageModel(output_dim, DROPOUT).to(DEVICE)

    # 3. 创建损失函数对象。
    # 修改②：一张胸片可同时有多个病变，CrossEntropyLoss 改为 BCEWithLogitsLoss。
    criterion = nn.BCEWithLogitsLoss()

    # 4. 创建优化器对象。
    # 修改③：复用优化 ANN 和 CNN Markdown 的 Adam；大批量使用同步放大的学习率。
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. 建立本次训练日志；每条终端输出同步保留到说明文档/训练记录。
    logger = TrainingLogger(RECORD_DIR)
    logger.write("胸部X光多标签分类训练开始")
    logger.write("device: %s" % DEVICE)
    logger.write(
        "train_images: %d, valid_images: %d, batch_size: %d, batches_per_epoch: %d, "
        "workers: %d, epochs: %d, lr: %s, early_stopping: %d"
        % (
            len(train_dataset),
            len(valid_dataset),
            BATCH_SIZE,
            len(dataloader),
            NUM_WORKERS,
            EPOCHS,
            LEARNING_RATE,
            EARLY_STOPPING_PATIENCE,
        )
    )
    logger.write("训练记录: %s" % logger.path)

    # 6. 修改④：训练前先验证磁盘最佳模型；首次训练才验证随机模型。
    logger.write(
        "参数更新规则: 训练集 BCEWithLogitsLoss -> loss.backward() -> Adam.step()；"
        "验证集不参与反向传播，只负责评价效果和选择最佳模型。"
    )
    logger.write(
        "最佳模型更新规则: 每轮结束后比较 Study 级 Macro-AUC；"
        "只有本轮 AUC 严格大于参照模型 AUC，才覆盖 best_model.pth。"
    )
    reference_model, reference_config = load_reference_checkpoint(output_dim=output_dim)
    if reference_model is None:
        reference_model = model
        reference_epoch = 0
        logger.write("训练前基线验证开始（首次训练，epoch 0 随机模型）")
    else:
        reference_epoch = int(reference_config.get("best_epoch", 0))
        logger.write(
            "训练前基线验证开始（读取现有 best_model.pth，记录 epoch %d）"
            % reference_epoch
        )
    baseline_metrics = evaluate(
        reference_model,
        valid_dataset,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        threshold=THRESHOLD,
        output=logger.write,
    )
    baseline_auc = baseline_metrics["macro_auc"]
    logger.write(
        "训练前基线 epoch: %d, val_loss: %.5f, val_acc: %.4f, auc: %.8f, f1: %.5f"
        % (
            reference_epoch,
            baseline_metrics["loss"],
            baseline_metrics["accuracy"],
            baseline_auc,
            baseline_metrics["macro_f1"],
        )
    )
    if reference_model is not model:
        del reference_model                     # 验证后释放参照模型，不占用训练内存
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # 7. 循环遍历 epoch；磁盘参照保护旧模型，轮内参照负责提前停止。
    best_auc = baseline_auc if math.isfinite(baseline_auc) else float("-inf")
    best_epoch, best_metrics = reference_epoch, baseline_metrics.copy()
    reference_metrics = baseline_metrics.copy()
    finite_epoch_auc_found = False
    run_best_auc = float("-inf")
    epochs_without_improvement = 0
    checkpoint_updated = False
    for epoch_idx in range(EPOCHS):
        # 7.1 记录总损失、标签判断数、正确数和开始时间。
        total_loss, total_samples, total_labels, total_correct = 0.0, 0, 0, 0
        start = time.time()
        reporter = ProgressReporter(
            "训练 epoch %d/%d（图片）" % (epoch_idx + 1, EPOCHS),
            len(train_dataset),
            output=logger.write,
        ).start()
        model.train()

        # 7.2 遍历数据加载器，获取每批次数据。
        try:
            for batch_idx, (x, y, _subject_ids, _study_ids) in enumerate(dataloader, start=1):
                # 7.2.1 切换训练模式，并把数据送入 CPU 或显卡。
                x = x.to(DEVICE, non_blocking=DEVICE.type == "cuda")
                y = y.to(DEVICE, non_blocking=DEVICE.type == "cuda")

                # 7.2.2 模型预测并计算损失。
                y_pred = model(x)
                loss = criterion(y_pred, y)

                # 7.2.3 梯度清零 + 反向传播 + 参数更新。
                # 修改：把梯度设为None，减少每个批次清零张量的时间和内存写入。
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                # 7.2.4 修改：多标签不能 argmax，每个病变分别用 sigmoid >= 0.5。
                prediction = torch.sigmoid(y_pred) >= THRESHOLD
                total_correct += (prediction == (y >= 0.5)).sum().item()

                # 7.2.5 统计损失、图片数和全部标签判断数。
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

        # 7.3 每轮使用当前内存模型验证，不加载磁盘参数，也不反向传播。
        metrics = evaluate(
            model,
            valid_dataset,
            batch_size=BATCH_SIZE,
            device=DEVICE,
            threshold=THRESHOLD,
            output=logger.write,
        )
        train_loss = total_loss / total_samples
        train_accuracy = total_correct / total_labels
        current_auc = metrics["macro_auc"]
        finite_epoch_auc_found = finite_epoch_auc_found or math.isfinite(current_auc)

        # 7.4 当前训练连续五轮不再刷新自己的最佳 AUC 时提前停止。
        run_improved = math.isfinite(current_auc) and current_auc > run_best_auc
        if run_improved:
            run_best_auc = current_auc
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # 7.5 保存比较前的磁盘参照数据；只有超过旧最佳 AUC 才覆盖参数。
        compared_epoch = reference_epoch
        compared_metrics = reference_metrics.copy()
        compared_auc = best_auc
        auc_change = (
            current_auc - compared_auc
            if math.isfinite(current_auc) and math.isfinite(compared_auc)
            else float("nan")
        )
        improved = math.isfinite(current_auc) and current_auc > best_auc
        if improved:
            checkpoint_updated = True
            best_auc, best_epoch, best_metrics = current_auc, epoch_idx + 1, metrics.copy()
            reference_epoch, reference_metrics = best_epoch, metrics.copy()
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            model_temp_path = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
            config_temp_path = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
            model_backup_path = MODEL_PATH.with_name(MODEL_PATH.name + ".backup")
            config_backup_path = CONFIG_PATH.with_name(CONFIG_PATH.name + ".backup")
            config_data = {
                "architecture": "resnet18",
                "label_names": LABEL_NAMES,
                "category_ids": CATEGORY_IDS,
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "dropout": DROPOUT,
                "threshold": THRESHOLD,
                "aggregation": "mean",
                "checkpoint_file": MODEL_PATH.name,
                "submission_columns": [
                    "Subject_id",
                    "Study_id",
                    "Predict_class",
                    "Probability",
                ],
                "best_epoch": best_epoch,
                "best_macro_auc": best_auc,
                "best_macro_f1": metrics["macro_f1"],
                "baseline_macro_auc": (
                    baseline_auc if math.isfinite(baseline_auc) else None
                ),
                "baseline_macro_f1": baseline_metrics["macro_f1"],
                "selection_metric": "macro_auc",
                "optimizer": "Adam",
                "learning_rate": LEARNING_RATE,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }

            # 修改⑤：先写临时文件并重新读取检查，成功后再替换原模型和配置。
            try:
                torch.save(model.state_dict(), model_temp_path)
                with config_temp_path.open("w", encoding="utf-8") as file:
                    json.dump(config_data, file, ensure_ascii=False, indent=2)

                try:
                    saved_state = torch.load(
                        model_temp_path, map_location="cpu", weights_only=True
                    )
                except TypeError:                # 兼容旧版 PyTorch，仅用于本地检查
                    saved_state = torch.load(model_temp_path, map_location="cpu")
                if set(saved_state) != set(model.state_dict()):
                    raise RuntimeError("临时模型参数不完整，保留原有 best_model.pth。")
                with config_temp_path.open("r", encoding="utf-8") as file:
                    saved_config = json.load(file)
                if saved_config.get("best_epoch") != best_epoch:
                    raise RuntimeError("临时模型配置校验失败，保留原有 config.json。")

                # 两个目标文件必须成对更新；第二个替换失败时恢复原来的一对文件。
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
        # 7.6 打印本轮与当前最佳参照模型的完整验证数据和保存决定。
        logger.write(
            "模型保存判断 | 本轮验证: val_loss=%.5f, val_acc=%.4f, auc=%.8f, f1=%.5f | "
            "参照模型: epoch=%d, val_loss=%.5f, val_acc=%.4f, auc=%.8f, f1=%.5f | "
            "决定依据: Study级Macro-AUC, AUC差值=%+.8f | 决定: %s"
            % (
                metrics["loss"],
                metrics["accuracy"],
                current_auc,
                metrics["macro_f1"],
                compared_epoch,
                compared_metrics["loss"],
                compared_metrics["accuracy"],
                compared_metrics["macro_auc"],
                compared_metrics["macro_f1"],
                auc_change,
                (
                    "更新 best_model.pth（本轮AUC严格大于参照AUC）"
                    if improved
                    else "不更新 best_model.pth（本轮AUC未严格大于参照AUC）"
                ),
            )
        )

        # 7.7 保持课堂 epoch/loss/acc/time 格式并补充官方指标。
        logger.write(
            "epoch: %d/%d, loss: %.5f, acc: %.4f, val_loss: %.5f, "
            "val_acc: %.4f, auc: %.5f, f1: %.5f, time: %.2fs, best_epoch: %d, "
            "early_stop: %d/%d%s"
            % (
                epoch_idx + 1,
                EPOCHS,
                train_loss,
                train_accuracy,
                metrics["loss"],
                metrics["accuracy"],
                metrics["macro_auc"],
                metrics["macro_f1"],
                time.time() - start,
                best_epoch,
                epochs_without_improvement,
                EARLY_STOPPING_PATIENCE,
                "，已保存最佳模型" if improved else "",
            )
        )

        # 7.8 修改：当前训练连续多轮 AUC 没有提高时结束，避免无效耗时。
        if should_stop_early(epochs_without_improvement):
            logger.write(
                "提前停止：验证集 Macro-AUC 已连续%d轮没有提高。"
                % epochs_without_improvement
            )
            break

    # 8. 所有训练轮次都无法计算 AUC 时，不能作出可靠的模型选择。
    if not finite_epoch_auc_found:
        raise RuntimeError(
            "所有训练轮次都无法计算 Macro-AUC，未更新 best_model.pth，请检查标签。"
        )

    # 9. 有限 AUC 未超过基线属于正常结果，明确说明不覆盖已有文件。
    selected_metrics = best_metrics
    if checkpoint_updated:
        logger.write(
            "训练完成，best_epoch: %d, best_auc: %.8f, best_f1: %.5f"
            % (best_epoch, best_auc, selected_metrics["macro_f1"])
        )
        logger.write("模型参数: %s" % MODEL_PATH)
    elif MODEL_PATH.is_file() and CONFIG_PATH.is_file():
        logger.write(
            "训练完成，没有训练轮次超过基线，保留原有 best_model.pth 和 config.json。"
        )
    else:
        logger.write(
            "训练完成，没有训练轮次超过基线，本次未生成 best_model.pth 和 config.json。"
        )
    return {
        "best_epoch": best_epoch,
        "best_macro_auc": best_auc,
        "best_macro_f1": selected_metrics["macro_f1"],
        "baseline_macro_auc": baseline_auc,
        "baseline_macro_f1": baseline_metrics["macro_f1"],
        "checkpoint_updated": checkpoint_updated,
        "model_path": MODEL_PATH,
        "config_path": CONFIG_PATH,
        "record_path": logger.path,
    }


# 测试入口：只负责训练和官方验证，不写测试集答案。
if __name__ == "__main__":
    # 1. 获取官方训练集和验证集。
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

    # 2. 模型训练；train() 内部每轮调用 evaluate() 显示当前拟合效果。
    train(train_dataset, valid_dataset, output_dim=CLASS_NUM)
