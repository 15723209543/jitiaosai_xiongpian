"""ResNet18、EfficientNet-B0、ConvNeXt-Tiny 联合推理；验证集选择概率融合比例。"""

import argparse
import hashlib
import json
import math
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import settings as cfg
from model import ImageDataset
from predict import load_predictor
from train_single import load_single_predictor, require_gpu
from utils import (ProgressReporter, aggregate_study_probabilities, calculate_metrics,
                   load_records, write_submission_csv)

CONVNEXT_PATH = cfg.MODEL_DIR / "single_convnext_tiny/best_model.pth"
OUTPUT_PATH = cfg.PROJECT_ROOT / "说明文档" / "实验归档" / "submission_joint.csv"
MODEL_NAMES = ("resnet18", "efficientnet_b0", "convnext_tiny")


def load_joint_models(device):
    for path in (cfg.MODEL_PATH, cfg.CONFIG_PATH, CONVNEXT_PATH):
        if not path.is_file():
            raise FileNotFoundError("联合推理缺少文件：%s" % path)
    dual = load_predictor(device=device)
    conv = load_single_predictor(CONVNEXT_PATH, device)
    if set(dual["models"]) != set(MODEL_NAMES[:2]) or set(conv["models"]) != {MODEL_NAMES[2]}:
        raise ValueError("必须加载真实的 ResNet18、EfficientNet-B0 和 ConvNeXt-Tiny。")
    for key in ("label_names", "category_ids", "image_size", "aggregation"):
        if dual["config"].get(key) != conv["config"].get(key):
            raise ValueError("两个参数文件的 %s 不一致，拒绝混合。" % key)
    if dual["config"].get("aggregation") != "mean":
        raise ValueError("目前联合推理仅支持 Study 平均概率。")
    models = dict(dual["models"], **conv["models"])
    return models, dual["config"], conv["config"], dual["blend_weight"]


def infer_studies(models, records, image_size, device, batch_size=8, labeled=False, output=print):
    if set(models) != set(MODEL_NAMES):
        raise ValueError("联合推理必须包含三个模型。")
    dataset = ImageDataset(records, image_size, labeled=labeled, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=device.type == "cuda")
    for model in models.values():
        model.eval()
    predictions = {name: [] for name in MODEL_NAMES}
    subjects, studies, labels = [], [], []
    completed = 0
    reporter = ProgressReporter("联合%s（图片）" % ("验证" if labeled else "预测"),
                                len(dataset), output=output).start()
    try:
        with torch.inference_mode():
            for batch in loader:
                if labeled:
                    x, y, batch_subjects, batch_studies = batch
                    labels.append(y.numpy())
                else:
                    x, batch_subjects, batch_studies = batch
                x = x.to(device, non_blocking=device.type == "cuda")
                for name in MODEL_NAMES:
                    probabilities = models[name](x).sigmoid().cpu().numpy()
                    if (probabilities.shape != (len(x), 10) or not np.isfinite(probabilities).all()):
                        raise ValueError("%s 的十标签输出无效。" % name)
                    predictions[name].append(probabilities)
                subjects.extend(map(str, batch_subjects))
                studies.extend(map(str, batch_studies))
                completed += len(x)
                reporter.update(completed)
    finally:
        reporter.stop()
    image_labels = np.concatenate(labels) if labeled else None
    result = None
    for name in MODEL_NAMES:
        aggregated = aggregate_study_probabilities(subjects, studies, np.concatenate(predictions[name]), image_labels)
        if result is None:
            result = {key: aggregated[key] for key in ("subject_ids", "study_ids", "labels")}
            result["probabilities"] = {}
        elif (result["subject_ids"] != aggregated["subject_ids"] or result["study_ids"] != aggregated["study_ids"]):
            raise ValueError("三个模型的 Study 顺序不一致。")
        result["probabilities"][name] = aggregated["probabilities"]
    return result


def combine_probabilities(probabilities, resnet_weight, convnext_weight):
    if (not math.isfinite(resnet_weight) or not math.isfinite(convnext_weight)
            or not 0 <= resnet_weight <= 1 or not 0 <= convnext_weight <= 1):
        raise ValueError("融合权重必须为 [0,1] 内的有限数。")
    arrays = [np.asarray(probabilities[name], dtype=np.float32) for name in MODEL_NAMES]
    if any(array.shape != arrays[0].shape for array in arrays) or arrays[0].ndim != 2 or arrays[0].shape[1] != 10:
        raise ValueError("三个模型的概率必须对齐为 N×10。")
    if any(not np.isfinite(array).all() or (array < 0).any() or (array > 1).any() for array in arrays):
        raise ValueError("模型概率必须是 [0,1] 内的有限数。")
    dual = resnet_weight * arrays[0] + (1 - resnet_weight) * arrays[1]
    return (1 - convnext_weight) * dual + convnext_weight * arrays[2]


def select_weight(studies, resnet_weight):
    # 固定原双模型内部比例，仅搜索 ConvNeXt 与旧融合之间的一个全局比例。
    # 包括 0 和 1，避免强制加入弱模型降低本次验证结果。
    candidates = []
    for weight in np.linspace(0, 1, 21):
        probabilities = combine_probabilities(studies["probabilities"], resnet_weight, float(weight))
        metrics = calculate_metrics(studies["labels"], probabilities)
        if math.isfinite(metrics["macro_auc"]):
            candidates.append((metrics["macro_auc"], float(weight), metrics))
    if not candidates:
        raise ValueError("验证集无法计算 AUROC，不能选择融合权重。")
    # AUROC 完全相同时优先 ConvNeXt，保持确定性。
    _, weight, metrics = max(candidates, key=lambda item: (item[0], item[1]))
    return weight, metrics


def write_checked_csv(studies, probabilities, records, output):
    output = Path(output)
    expected = {(str(r["subject_id"]), str(r["study_id"])) for r in records}
    actual = set(zip(studies["subject_ids"], studies["study_ids"]))
    if actual != expected or len(studies["study_ids"]) != len(expected):
        raise ValueError("预测 Study 覆盖不完整或存在重复。")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".csv", delete=False) as file:
        temporary = Path(file.name)
    try:
        count = write_submission_csv(studies["subject_ids"], studies["study_ids"], probabilities, temporary)
        if count != len(expected) * 10:
            raise ValueError("提交行数不等于 Study 数量的十倍。")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅检查实际权重和一个完整验证 Study，不生成提交文件")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size 必须大于0。")
    torch.set_num_threads(cfg.NUM_THREADS)
    try:
        device = require_gpu() if args.device == "cuda" else torch.device("cpu")
    except RuntimeError as error:
        parser.exit(1, str(error) + "\n")
    models, dual_config, conv_config, resnet_weight = load_joint_models(device)
    print("三个模型严格加载成功，FP32推理，设备:", device)
    print("历史验证 AUROC: 旧双模型=%.8f，ConvNeXt=%.8f" % (
        dual_config["best_macro_auc"], conv_config["best_macro_auc"]))
    valid_records = load_records(cfg.DATA_ROOT / "valid.csv", cfg.DATA_ROOT / "valid", labeled=True)
    if args.check:
        first = valid_records[0]
        group = [r for r in valid_records if (r["subject_id"], r["study_id"]) == (first["subject_id"], first["study_id"])]
        studies = infer_studies(models, group, dual_config["image_size"], device, args.batch_size, labeled=True)
        combine_probabilities(studies["probabilities"], resnet_weight, 0.5)
        print("检查通过：三个模型均输出有效十标签概率，Study 聚合和融合可用；未启动全量推理。")
        return
    validation = infer_studies(models, valid_records, dual_config["image_size"], device, args.batch_size, labeled=True)
    convnext_weight, metrics = select_weight(validation, resnet_weight)
    weights = {"resnet18": (1 - convnext_weight) * resnet_weight,
               "efficientnet_b0": (1 - convnext_weight) * (1 - resnet_weight), "convnext_tiny": convnext_weight}
    print("验证集选定权重:", weights, "| AUROC=%.8f" % metrics["macro_auc"])
    test_records = load_records(cfg.DATA_ROOT / "test.csv", cfg.DATA_ROOT / "test", labeled=False)
    test = infer_studies(models, test_records, dual_config["image_size"], device, args.batch_size)
    probabilities = combine_probabilities(test["probabilities"], resnet_weight, convnext_weight)
    count = write_checked_csv(test, probabilities, test_records, args.output)
    report = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "models": list(MODEL_NAMES), "weights": weights, "weight_selection": "valid Study Macro-AUROC",
              "validation_metrics": metrics, "device": str(device), "precision": "fp32",
              "torch_version": str(torch.__version__), "image_size": dual_config["image_size"],
              "batch_size": args.batch_size, "test_images": len(test_records), "study_count": len(test["study_ids"]),
              "csv_rows": count, "csv_sha256": sha256(args.output),
              "checkpoints": [{"path": str(p), "sha256": sha256(p)} for p in (cfg.MODEL_PATH, CONVNEXT_PATH)],
              "dual_config_sha256": sha256(cfg.CONFIG_PATH)}
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("联合推理完成：%d张图片，%d个Study，%d条数据行。" % (len(test_records), len(test["study_ids"]), count))
    print("提交CSV:", args.output.resolve())
    print("融合与权重核验记录:", report_path.resolve())


if __name__ == "__main__":
    main()
