"""独立预测五个模型；逐类三票通过后生成十类完整概率 CSV。"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import MODEL_NAMES, ImageDataset, ImageModel
from utils import (
    ProgressReporter, aggregate_study_probabilities, calculate_metrics,
    load_records, majority_vote, write_submission_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]
TEST_CSV = PROJECT_ROOT / "cxr_first" / "test.csv"
TEST_IMAGE_DIR = PROJECT_ROOT / "cxr_first" / "test"
MODEL_PATH = SUBMISSION_DIR / "model" / "best_model.pth"
OUTPUT_CSV = SUBMISSION_DIR / "results" / "submission.csv"


def evaluate(model, valid_dataset, batch_size=32, num_workers=2, device=None, output=print):
    """来源：复用 submission2 的课堂 CNN todo4 验证步骤；按 Study 计算 AUC/F1。"""

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    probabilities, labels, subjects, studies = [], [], [], []
    total_loss, total_images = 0.0, 0
    reporter = ProgressReporter("验证（图片）", len(valid_dataset), output=output).start()
    try:
        with torch.inference_mode():
            for images, target, subject_ids, study_ids in dataloader:
                images = images.to(device, non_blocking=device.type == "cuda")
                target = target.to(device, non_blocking=device.type == "cuda")
                logits = model(images)
                total_loss += criterion(logits, target).item() * len(images)
                total_images += len(images)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                labels.append(target.cpu().numpy())
                subjects.extend(subject_ids)
                studies.extend(study_ids)
                reporter.update(total_images)
    finally:
        reporter.stop()
    aggregated = aggregate_study_probabilities(
        subjects, studies, np.concatenate(probabilities), np.concatenate(labels)
    )
    metrics = calculate_metrics(aggregated["labels"], aggregated["probabilities"])
    metrics["loss"] = total_loss / total_images
    metrics["study_count"] = len(aggregated["study_ids"])
    metrics.update(aggregated)  # 修改：训练时缓存 Study 级概率，五模型验证后计算三票 AUC。
    return metrics


def predict_model(model, dataset, batch_size, num_workers, device, output=print):
    """来源：改写课堂 CNN todo4；单个模型独立预测后按 Study 聚合。"""

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    probabilities, subjects, studies = [], [], []
    reporter = ProgressReporter("预测（图片）", len(dataset), output=output).start()
    count = 0
    try:
        with torch.inference_mode():
            for images, subject_ids, study_ids in dataloader:
                logits = model(images.to(device, non_blocking=device.type == "cuda"))
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                subjects.extend(subject_ids)
                studies.extend(study_ids)
                count += len(images)
                reporter.update(count)
    finally:
        reporter.stop()
    return aggregate_study_probabilities(subjects, studies, np.concatenate(probabilities))


def predict(test_csv=TEST_CSV, image_dir=TEST_IMAGE_DIR, model_path=MODEL_PATH,
            output_csv=OUTPUT_CSV, batch_size=64, num_workers=2, device=None,
            model_factory=None):
    """来源：改写 submission3 预测；读五模型组合最佳并按三票规则写 CSV。"""

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location="cpu")
    if tuple(checkpoint.get("model_names", ())) != MODEL_NAMES:
        raise ValueError("模型文件必须按固定顺序包含五个独立模型。")
    if checkpoint.get("ensemble_best_epoch", 0) < 1:
        raise ValueError("五模型尚未完成有效训练，不能用训练前基线生成提交文件。")
    if set(checkpoint.get("ensemble_best_states", {})) != set(MODEL_NAMES):
        raise ValueError("模型文件缺少五模型组合最佳参数。")
    model_factory = model_factory or ImageModel
    records = load_records(test_csv, image_dir, labeled=False)
    dataset = ImageDataset(records, image_size=int(checkpoint["image_size"]), labeled=False)
    all_probabilities = []
    first_subjects, first_studies = None, None
    for name in MODEL_NAMES:
        print("独立预测: %s" % name, flush=True)
        model = model_factory(name).to(device)
        model.load_state_dict(checkpoint["ensemble_best_states"][name], strict=True)
        result = predict_model(model, dataset, batch_size, num_workers, device)
        if first_subjects is None:
            first_subjects, first_studies = result["subject_ids"], result["study_ids"]
        elif result["subject_ids"] != first_subjects or result["study_ids"] != first_studies:
            raise RuntimeError("五个模型的 Study 顺序不一致。")
        all_probabilities.append(result["probabilities"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 五个概率的中位数大于0.5，当且仅当该类别获得至少三张阳性票。
    vote_probability = majority_vote(all_probabilities)
    rows = write_submission_csv(first_subjects, first_studies, vote_probability, output_csv)
    print("预测完成，结果文件: %s" % output_csv, flush=True)
    print("测试图片: %d, Study: %d, CSV结果行: %d" % (
        len(dataset), len(first_studies), rows
    ), flush=True)
    return {"output_csv": Path(output_csv), "study_count": len(first_studies), "row_count": rows}


if __name__ == "__main__":
    predict()
