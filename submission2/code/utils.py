"""赛事 CSV、图片路径、Study 级指标与终端心跳。"""

import csv
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASS_NUM = 10


def parse_target(value):
    """自写：把官方分号多标签（例如 7;6;8）转为十维 multi-hot。"""
    tokens = str(value).strip().split(";")
    try:
        ids = [int(token.strip()) for token in tokens]
    except ValueError as exc:
        raise ValueError("Predict_class 必须是分号分隔的类别编号") from exc
    if not ids or len(ids) != len(set(ids)) or any(not 1 <= i <= CLASS_NUM for i in ids):
        raise ValueError("Predict_class 必须为不重复的 1-10 类别")
    if 10 in ids and len(ids) > 1:
        raise ValueError("类别10不可与病变类别并存")
    target = np.zeros(CLASS_NUM, dtype=np.float32)
    target[np.asarray(ids) - 1] = 1
    return target


def read_image(path):
    """自写：完整解码胸片；删除旧版 JPEG draft，绝不裁剪。"""
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def load_records(csv_path, image_root, labeled=True):
    """复用既有 utils 的三级目录与分号标签逻辑，保留所有图片。"""
    data = pd.read_csv(csv_path, dtype=str).fillna("")
    fields = ["Dicom_id", "Subject_id", "Study_id"] + (["Predict_class"] if labeled else [])
    if data.empty or any(field not in data for field in fields):
        raise ValueError("数据清单为空或缺少必需字段: %s" % csv_path)
    if data["Dicom_id"].duplicated().any():
        raise ValueError("清单存在重复 Dicom_id")
    records, study_labels = [], {}
    for row in data.itertuples(index=False):
        subject, study, dicom = str(row.Subject_id).strip(), str(row.Study_id).strip(), str(row.Dicom_id).strip()
        if not all((subject, study, dicom)):
            raise ValueError("数据清单包含空 ID")
        base = Path(image_root) / subject / study / dicom
        paths = [base] if base.suffix.lower() in (".jpg", ".jpeg", ".png") else [base.with_suffix(s) for s in (".jpg", ".jpeg", ".png")]
        matches = [path for path in paths if path.is_file() and path.stat().st_size > 0]
        if len(matches) != 1:
            raise FileNotFoundError("图片不存在或不唯一: %s" % base)
        record = {"image_path": matches[0], "subject_id": subject, "study_id": study}
        if labeled:
            label = parse_target(row.Predict_class)
            if study in study_labels and not np.array_equal(study_labels[study], label):
                raise ValueError("同一 Study 标签不一致: %s" % study)
            study_labels[study] = label
            record["labels"] = label
        records.append(record)
    return records


def aggregate_studies(subject_ids, study_ids, probabilities, labels=None):
    """复用既有 utils 的 Study 聚合思路；多张片概率取平均。"""
    groups = {}
    for i, key in enumerate(zip(subject_ids, study_ids)):
        if key not in groups:
            groups[key] = [[], None if labels is None else labels[i]]
        groups[key][0].append(probabilities[i])
        if labels is not None and not np.array_equal(groups[key][1], labels[i]):
            raise ValueError("同一 Study 标签不一致: %s" % (key,))
    keys = list(groups)
    return ([key[0] for key in keys], [key[1] for key in keys],
            np.asarray([np.mean(groups[key][0], axis=0) for key in keys]),
            None if labels is None else np.asarray([groups[key][1] for key in keys]))


def calculate_metrics(labels, probabilities):
    """复用既有 Study 级指标；仅对同时有正负样本的类别求 ROC-AUC。"""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if labels.shape != probabilities.shape or labels.ndim != 2 or labels.shape[1] != CLASS_NUM:
        raise ValueError("标签/概率必须为相同形状的十列二维数组")
    from sklearn.metrics import f1_score, roc_auc_score
    aucs = [roc_auc_score(labels[:, c], probabilities[:, c]) for c in range(CLASS_NUM)
            if np.unique(labels[:, c]).size == 2]
    pred = probabilities > 0.5
    return {"macro_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
            "accuracy": float((pred == labels).mean()), "auc_classes": len(aucs)}


def write_submission_csv(subject_ids, study_ids, probabilities, output_csv):
    """复用既有官方提交格式；每个 Study 固定十类及原始概率。"""
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(study_ids), CLASS_NUM) or len(subject_ids) != len(study_ids):
        raise ValueError("提交 ID 与十类概率数量不符")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("概率必须为[0,1]内有限数")
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        for subject, study, vector in zip(subject_ids, study_ids, probabilities):
            for category, value in enumerate(vector, 1):
                writer.writerow([subject, study, category, "%.8f" % value])
    return len(study_ids) * CLASS_NUM


class ProgressReporter:
    """复用既有训练终端心跳，慢批次时也每20秒输出真实进度。"""

    def __init__(self, stage, total, output=print):
        self.stage, self.total, self.output = stage, total, output
        self.count, self.detail = 0, ""
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        """复用既有心跳启动逻辑。"""
        self.output("%s 开始，进度: 0/%d" % (self.stage, self.total))
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        """复用既有心跳线程；只报告真实完成数量。"""
        while not self.stop_event.wait(20):
            self.output("%s 进行中，进度: %d/%d %s" % (self.stage, self.count, self.total, self.detail))

    def update(self, count, detail=""):
        """复用既有进度更新接口。"""
        self.count, self.detail = count, detail

    def stop(self):
        """复用既有心跳停止逻辑。"""
        self.stop_event.set()
        self.thread.join(timeout=1)
