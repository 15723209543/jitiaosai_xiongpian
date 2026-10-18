"""
案例:
    使用课堂 CNN 完成模型测试。

本文件只保留课堂 CNN 的 todo4，并区分两种调用:
    1. train.py 调用 evaluate()：验证集有 y，只计算并返回当前模型指标。
    2. 直接运行 predict.py main：读取测试集和最佳模型，只在这里生成 submission.csv。
"""

# 导包
import json                                     # 读取训练时保存的模型配置
from pathlib import Path                        # 固定模型、测试集和结果路径

import numpy as np                              # 汇总每批概率和标签
import torch                                    # PyTorch 框架
import torch.nn as nn                           # 验证损失函数
from torch.utils.data import DataLoader         # 数据加载器

from model import ImageDataset, ImageModel
from utils import (
    ProgressReporter,
    aggregate_study_probabilities,
    calculate_metrics,
    load_records,
    write_submission_csv,
)


# 2026 本地预测固定路径；从任意工作目录运行都定位到当前项目。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "cxr_first"
TEST_CSV = DATA_ROOT / "test.csv"
TEST_IMAGE_DIR = DATA_ROOT / "test"
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = SUBMISSION_DIR / "model" / "best_model.pth"
CONFIG_PATH = SUBMISSION_DIR / "model" / "config.json"
OUTPUT_CSV = SUBMISSION_DIR / "results" / "submission.csv"
NUM_WORKERS = 2


# todo 4.1 训练过程中，测试有标签验证集。
def evaluate(
    model,
    valid_dataset,
    batch_size=16,
    device=None,
    threshold=0.5,
    output=print,
):
    """来源：改写复用 `day07/01_CNN案例_图像分类.py` todo4；增加 Study 聚合和官方指标。"""

    # 1. 创建验证集数据加载器。
    # 2. 使用 train.py 当前正在训练的模型，不重新读取旧参数。
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = model.to(device)
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    # 3. 遍历验证集，保存每张图片的真实标签、预测概率和两个 ID。
    total_loss, total_samples = 0.0, 0
    probabilities, labels, subject_ids, study_ids = [], [], [], []
    reporter = ProgressReporter("验证（图片）", len(valid_dataset), output=output).start()
    try:
        with torch.no_grad():
            for batch_idx, (x, y, batch_subjects, batch_studies) in enumerate(dataloader, start=1):
                x, y = x.to(device), y.to(device)
                y_pred = model(x)
                loss = criterion(y_pred, y)

                probability = torch.sigmoid(y_pred).cpu().numpy()
                probabilities.append(probability)
                labels.append(y.cpu().numpy())
                subject_ids.extend(str(value) for value in batch_subjects)
                study_ids.extend(str(value) for value in batch_studies)
                total_loss += loss.item() * len(y)
                total_samples += len(y)
                reporter.update(
                    total_samples,
                    "batch: %d/%d, loss: %.5f"
                    % (batch_idx, len(dataloader), total_loss / total_samples),
                )
    finally:
        reporter.stop()

    # 4. 修改①：同一 Study 的多张图片概率先取平均，再计算比赛指标。
    if not probabilities:
        raise ValueError("验证集中没有可预测的图片。")
    aggregated = aggregate_study_probabilities(
        subject_ids,
        study_ids,
        np.concatenate(probabilities, axis=0),
        np.concatenate(labels, axis=0),
    )
    metrics = calculate_metrics(
        aggregated["labels"], aggregated["probabilities"], threshold
    )
    metrics["loss"] = total_loss / total_samples
    metrics["study_count"] = len(aggregated["study_ids"])

    # 5. 某类别没有同时出现正/负样本时明确说明，不让 AUC 直接报错。
    if metrics["excluded_auc_classes"]:
        output(
            "验证 AUC 跳过类别（缺少正样本或负样本）: %s"
            % metrics["excluded_auc_classes"]
        )
    return metrics


# todo 4.2 使用测试集生成正式提交文件。
def predict(
    test_csv=TEST_CSV,
    image_dir=TEST_IMAGE_DIR,
    output_csv=OUTPUT_CSV,
    model_path=MODEL_PATH,
    config_path=CONFIG_PATH,
    device=None,
):
    """来源：改写复用课堂 CNN todo4 的“建模→加载参数→eval→预测”；增加官方 CSV 写出。"""

    # 1. 读取 train.py 与最佳参数同步保存的模型配置。
    test_csv, image_dir = Path(test_csv), Path(image_dir)
    output_csv, model_path, config_path = Path(output_csv), Path(model_path), Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError("模型配置不存在，请先运行 train.py: %s" % config_path)
    if not model_path.is_file():
        raise FileNotFoundError("模型参数不存在，请先运行 train.py: %s" % model_path)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    label_names = list(config.get("label_names") or [])
    category_ids = list(config.get("category_ids") or [])
    expected_columns = ["Subject_id", "Study_id", "Predict_class", "Probability"]
    if len(label_names) != 10 or category_ids != list(range(1, 11)):
        raise ValueError("config.json 必须包含顺序固定的10个标签和类别编号1-10。")
    if config.get("submission_columns") != expected_columns:
        raise ValueError("config.json 的 submission_columns 与2026规程不一致。")

    # 2. 修改①：严格按 test.csv 清单构建无标签测试集，不扫描或遗漏图片。
    test_records = load_records(test_csv, image_dir, labeled=False)
    test_dataset = ImageDataset(
        test_records,
        image_size=int(config.get("image_size", 160)),
        labeled=False,
    )
    dataloader = DataLoader(
        test_dataset,
        batch_size=int(config.get("batch_size", 16)),
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device or torch.device("cuda" if torch.cuda.is_available() else "cpu")).type == "cuda",
    )

    # 3. 创建与训练完全相同的 CNN，并加载规定的 .pth 参数。
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = ImageModel(len(label_names), float(config.get("dropout", 0.5))).to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:                              # 兼容旧版 PyTorch，仅便于本地检查
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 4. 按课堂 todo4 顺序完成测试集预测；测试集没有 y，不能打印准确率。
    probabilities, subject_ids, study_ids = [], [], []
    completed_images = 0
    reporter = ProgressReporter("预测（图片）", len(test_dataset)).start()
    try:
        with torch.no_grad():
            for batch_idx, (x, batch_subjects, batch_studies) in enumerate(dataloader, start=1):
                x = x.to(device, non_blocking=device.type == "cuda")
                y_pred = model(x)
                probabilities.append(torch.sigmoid(y_pred).cpu().numpy())
                subject_ids.extend(str(value) for value in batch_subjects)
                study_ids.extend(str(value) for value in batch_studies)
                completed_images += len(x)
                reporter.update(
                    completed_images,
                    "batch: %d/%d" % (batch_idx, len(dataloader)),
                )
    finally:
        reporter.stop()
    if not probabilities:
        raise ValueError("测试集中没有可预测的图片。")

    # 5. 修改②：按 Study 平均多视图概率，只有本函数调用 CSV 写出工具。
    aggregated = aggregate_study_probabilities(
        subject_ids,
        study_ids,
        np.concatenate(probabilities, axis=0),
    )
    row_count = write_submission_csv(
        aggregated["subject_ids"],
        aggregated["study_ids"],
        aggregated["probabilities"],
        output_csv,
        threshold=float(config.get("threshold", 0.5)),
        category_ids=category_ids,
    )

    # 6. 只报告可确认的信息，不伪造测试准确率。
    print("预测完成，结果文件: %s" % output_csv, flush=True)
    print(
        "测试图片: %d, Study: %d, CSV结果行: %d"
        % (len(test_dataset), len(aggregated["study_ids"]), row_count),
        flush=True,
    )
    return {
        "output_csv": output_csv,
        "image_count": len(test_dataset),
        "study_count": len(aggregated["study_ids"]),
        "row_count": row_count,
    }


# 正式预测入口：右键运行或执行 python submission/code/predict.py。
if __name__ == "__main__":
    predict()
