"""2026 比赛第 7 条：复用 predict.py 推理流程的端到端耗时核验。"""

import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent / "code"
sys.path.insert(0, str(CODE_DIR))

from predict import load_predictor, predict_study  # noqa: E402
from settings import CONFIG_PATH, DATA_ROOT, MODEL_PATH, OUTPUT_CSV  # noqa: E402
from utils import IMAGE_SUFFIXES, load_records, write_submission_csv  # noqa: E402


def _sample_images(folder, expected_count):
    """来源：本项目自行编写；只读取主办方提供的抽样单图及三级目录 ID。"""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError("耗时图片目录不存在: %s" % folder)
    paths = sorted(path for path in folder.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if len(paths) != expected_count:
        raise ValueError("%s 必须包含 %d 张图片，实际为 %d 张。" %
                         (folder, expected_count, len(paths)))
    samples = []
    for path in paths:
        parts = path.relative_to(folder).parts
        if len(parts) != 3:
            raise ValueError("耗时图片须保留 subject/study/image 三级目录: %s" % path)
        samples.append({"subject_id": parts[0], "study_id": parts[1],
                        "dicom_id": path.stem, "image_path": path})
    return samples


def _read_submission_rows(path):
    """来源：本项目自行编写；读取最终提交 CSV，核对四列、重复行和十类完整性。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("先运行 predict.py 生成最终 submission.csv: %s" % path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["Subject_id", "Study_id", "Predict_class", "Probability"]:
            raise ValueError("最终 submission.csv 的四列字段或顺序不符合要求。")
        rows = {}
        for row in reader:
            key = (row["Subject_id"], row["Study_id"], int(row["Predict_class"]))
            probability = float(row["Probability"])
            if key in rows or not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("最终 submission.csv 存在重复类别或无效概率: %s" % (key,))
            rows[key] = row["Probability"]
    return rows


def _audit_complete_studies(samples, predictor, official_rows, test_csv, image_dir, temp_parent):
    """来源：本项目自行编写；计时之外，用完整测试 Study 核对最终 CSV。"""
    records = load_records(test_csv, image_dir, labeled=False)
    studies = {}
    for record in records:
        studies.setdefault((record["subject_id"], record["study_id"]), []).append(record)
    mismatched = set()
    checked = {}
    with tempfile.TemporaryDirectory(prefix="cxr_audit_", dir=temp_parent) as temp_dir:
        comparison_csv = Path(temp_dir) / "study.csv"
        for sample in samples:
            study_key = (sample["subject_id"], sample["study_id"])
            if study_key not in checked:
                group = studies.get(study_key)
                if not group or sample["dicom_id"] not in {record["dicom_id"] for record in group}:
                    raise ValueError("抽样图片不在官方完整测试集中: %s" % sample["image_path"])
                subject_id, study_id, probabilities = predict_study(group, predictor)
                write_submission_csv([subject_id], [study_id],
                                     np.asarray([probabilities]), comparison_csv)
                measured = _read_submission_rows(comparison_csv)
                checked[study_key] = all(
                    measured.get((subject_id, study_id, category)) ==
                    official_rows.get((subject_id, study_id, category))
                    for category in range(1, 11))
            if not checked[study_key]:
                mismatched.add((study_key, sample["dicom_id"]))
    return len(mismatched)


def run_cost(pictures_100, pictures_5, test_csv=DATA_ROOT / "test.csv",
             image_dir=DATA_ROOT / "test", submission_csv=OUTPUT_CSV,
             model_path=MODEL_PATH, config_path=CONFIG_PATH, device=None,
             expected_sample_count=100, expected_warmup_count=5, output=print):
    """来源：本项目自行编写；抽样单图计时，另用完整 Study 核对正式 CSV。"""
    predictor = load_predictor(model_path, config_path, device)
    samples = _sample_images(pictures_100, expected_sample_count)
    warmups = _sample_images(pictures_5, expected_warmup_count)
    official_rows = _read_submission_rows(submission_csv)
    for record in warmups:
        predict_study([record], predictor)
    if predictor["device"].type == "cuda":
        torch.cuda.synchronize(predictor["device"])

    times = [[] for _ in samples]
    with tempfile.TemporaryDirectory(prefix="cxr_cost_", dir=Path(submission_csv).parent) as temp_dir:
        temporary_csv = Path(temp_dir) / "one_study.csv"
        for round_index in range(3):
            for index, record in enumerate(samples):
                if predictor["device"].type == "cuda":
                    torch.cuda.synchronize(predictor["device"])
                started = time.perf_counter()
                subject_id, study_id, probabilities = predict_study([record], predictor)
                write_submission_csv([subject_id], [study_id],
                                     np.asarray([probabilities]), temporary_csv)
                if predictor["device"].type == "cuda":
                    torch.cuda.synchronize(predictor["device"])
                times[index].append(time.perf_counter() - started)
            output("耗时核验第 %d/3 轮完成：%d 张。" % (round_index + 1, len(samples)))
    per_image = [sum(values) / 3.0 for values in times]
    average = sum(per_image) / len(per_image)
    if Path(test_csv).is_file() and Path(image_dir).is_dir():
        mismatch_count = _audit_complete_studies(
            samples, predictor, official_rows, test_csv, image_dir,
            Path(submission_csv).parent)
        comparison = "完整 Study 独立核对 %d 张，不一致 %d 张" % (len(samples), mismatch_count)
    else:
        mismatch_count = None
        comparison = "未提供完整官方测试集，无法核对最终 submission.csv"
    output("[CONCLUSION] 结论：%d 张样本、batch=1 串行、连续 3 轮；单张端到端墙钟时间先按每张 3 轮取均值，"
           "再对 %d 张取平均，最终平均耗时 %.6f 秒，%s 100 秒上限；%s；推理精度 fp32。" %
           (len(samples), len(samples), average, "未超过" if average <= 100 else "超过",
            comparison))
    if mismatch_count:
        raise RuntimeError("耗时脚本与最终提交 CSV 不一致；禁止提交，请检查模型、图片和 CSV 版本。")
    return {"sample_count": len(samples), "mismatch_count": mismatch_count,
            "average_seconds": average, "times": per_image}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("用法：python submission/cost.py pictures_100 pictures_5")
    run_cost(sys.argv[1], sys.argv[2])
