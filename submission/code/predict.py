"""课堂 CNN todo4：验证和独立预测；只有本文件入口写提交 CSV。"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import ClassroomCNN, ImageDataset
from utils import ProgressReporter, aggregate_studies, calculate_metrics, load_records, write_submission_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = SUBMISSION_DIR / "model" / "best_model.pth"
TEST_CSV = PROJECT_ROOT / "cxr_first" / "test.csv"
TEST_DIR = PROJECT_ROOT / "cxr_first" / "test"
OUTPUT_CSV = SUBMISSION_DIR / "results" / "submission.csv"


def infer(model, dataset, batch_size=32, num_workers=2, device=None, output=print):
    """改写课堂 CNN todo4：一次前向推理，按 Study 汇集概率和可选真值。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        persistent_workers=num_workers > 0, pin_memory=device.type == "cuda")
    model.eval()
    probabilities, labels, subjects, studies = [], [], [], []
    loss_sum = image_count = 0
    reporter = ProgressReporter("验证" if dataset.labeled else "预测", len(dataset), output).start()
    try:
        with torch.inference_mode():
            for batch in loader:
                if dataset.labeled:
                    images, targets, subject_ids, study_ids = batch
                    targets = targets.to(device, non_blocking=device.type == "cuda")
                else:
                    images, subject_ids, study_ids = batch
                logits = model(images.to(device, non_blocking=device.type == "cuda"))
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                if dataset.labeled:
                    labels.append(targets.cpu().numpy())
                    loss_sum += nn.functional.binary_cross_entropy_with_logits(logits, targets).item() * len(images)
                subjects.extend(subject_ids)
                studies.extend(study_ids)
                image_count += len(images)
                reporter.update(image_count)
    finally:
        reporter.stop()
    grouped = aggregate_studies(subjects, studies, np.concatenate(probabilities),
                                np.concatenate(labels) if labels else None)
    result = {"subject_ids": grouped[0], "study_ids": grouped[1], "probabilities": grouped[2]}
    if dataset.labeled:
        result.update(calculate_metrics(grouped[3], grouped[2]))
        result["loss"] = loss_sum / image_count
    return result


def predict(test_csv=TEST_CSV, test_dir=TEST_DIR, model_path=MODEL_PATH,
            output_csv=OUTPUT_CSV, batch_size=32, num_workers=2, device=None):
    """改写课堂 CNN todo4：仅此入口读取最佳参数并生成可提交 CSV。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "cnn_v2" or "state_dict" not in checkpoint:
        raise ValueError("模型文件不是 submission2 的 CNN 最佳权重")
    dataset = ImageDataset(load_records(test_csv, test_dir, labeled=False),
                           image_size=int(checkpoint["image_size"]),
                           mode=checkpoint["mode"], labeled=False)
    model = ClassroomCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    result = infer(model, dataset, batch_size, num_workers, device)
    rows = write_submission_csv(result["subject_ids"], result["study_ids"],
                                result["probabilities"], output_csv)
    print("预测完成，图片: %d, Study: %d, CSV结果行: %d" %
          (len(dataset), len(result["study_ids"]), rows), flush=True)
    print("结果文件: %s" % output_csv, flush=True)
    return output_csv


if __name__ == "__main__":
    predict()
