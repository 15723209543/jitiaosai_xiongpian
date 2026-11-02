"""赛事 CSV、影像读取和提交文件；仅依赖赛方提供的数据。"""

import csv
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NUM = 10
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CXR_DATA_ROOT", ROOT / "cxr_first"))
if not DATA_ROOT.is_absolute():
    DATA_ROOT = ROOT / DATA_ROOT
MODEL_PATH = PACKAGE / "model" / "best_model.pth"
CONFIG_PATH = PACKAGE / "model" / "config.json"
OUTPUT_PATH = PACKAGE / "submission.csv"
PRETRAIN_PATH = PACKAGE / "pretrain_model" / "efficientnet_v2_s-dd5fe13b.pth"
PRETRAIN_URL = "https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth"
PRETRAIN_SHA256 = "dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74"
GATES = (0.22646039227644602, 0.37183054288228345, 0.5113893647988637,
         0.41215046246846515, 0.6132239699363708, 0.40210094054539997,
         0.44040076931317645, 0.47337210178375244, 0.5131354431311289,
         0.4399155179659525)


def parse_target(text):
    """自编：复用原 utils.py 的分号多标签规则，保留全部阳性类别。"""
    tokens = str(text).strip().split(";")
    try:
        classes = [int(token.strip()) for token in tokens]
    except ValueError as error:
        raise ValueError(f"标签格式错误：{text}") from error
    if len(set(classes)) != len(classes) or any(not 1 <= item <= CLASS_NUM for item in classes):
        raise ValueError(f"标签重复或超出 1-10：{text}")
    if 10 in classes and len(classes) > 1:
        raise ValueError(f"第 10 类不能与其他类别同时出现：{text}")
    target = np.zeros(CLASS_NUM, dtype=np.float32)
    target[np.asarray(classes) - 1] = 1.0
    return target


def load_records(csv_path, image_dir, labeled=True):
    """自编：复用原 utils.py 的三级目录定位和 Study 标签一致性校验。"""
    csv_path, image_dir = Path(csv_path), Path(image_dir)
    if not csv_path.is_file() or not image_dir.is_dir():
        raise FileNotFoundError(f"缺少 CSV 或图片目录：{csv_path}，{image_dir}")
    records, seen, owners, labels_by_study = [], set(), {}, {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Dicom_id", "Subject_id", "Study_id"}
        if labeled:
            required.add("Predict_class")
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} 缺少列：{sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            dicom, subject, study = (str(row[key] or "").strip() for key in
                                     ("Dicom_id", "Subject_id", "Study_id"))
            if not dicom or not subject or not study or dicom in seen:
                raise ValueError(f"空 ID 或重复 Dicom_id：{dicom}")
            seen.add(dicom)
            if study in owners and owners[study] != subject:
                raise ValueError(f"Study_id 对应多个 Subject_id：{study}")
            owners[study] = subject
            base = image_dir / subject / study / dicom
            candidates = [base] if base.suffix.lower() in (".jpg", ".jpeg", ".png") else [
                base.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png")]
            matches = [path for path in candidates if path.is_file() and path.stat().st_size > 0]
            if len(matches) != 1:
                raise FileNotFoundError(f"图片缺失或不唯一：{base}")
            record = dict(path=matches[0], subject=subject, study=study, dicom=dicom,
                          view=str(row.get("ViewPosition") or "").strip().upper())
            if labeled:
                target = parse_target(row.get("Predict_class", ""))
                if study in labels_by_study and not np.array_equal(labels_by_study[study], target):
                    raise ValueError(f"同一 Study 的图片标签不一致：{study}")
                labels_by_study[study] = target
                record["labels"] = target
            records.append(record)
    if not records:
        raise ValueError(f"CSV 没有图片：{csv_path}")
    return records


def group_records(records):
    """自编：按 Subject_id/Study_id 聚合全部视图，训练与推理共用。"""
    groups = OrderedDict()
    for record in records:
        key = (record["subject"], record["study"])
        if key not in groups:
            groups[key] = dict(subject=key[0], study=key[1], views=[],
                               labels=record.get("labels"))
        groups[key]["views"].append(record)
    for group in groups.values():
        group["views"].sort(key=lambda record: (record["view"], record["dicom"]))
    return list(groups.values())


def read_image(path, size=384):
    """自编：沿用原项目 JPEG draft 解码；完整缩放，不裁剪胸片。"""
    with Image.open(path) as image:
        if image.format == "JPEG":
            image.draft("RGB", (size, size))
        return image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def write_submission_csv(subjects, studies, probabilities, path=OUTPUT_PATH):
    """自编：按原 2026 提交格式写每个 Study 的十类原始概率。"""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(studies), CLASS_NUM) or len(subjects) != len(studies):
        raise ValueError("预测概率与 Study 数量或十类别不一致")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("预测概率必须是 [0,1] 范围内的有限数")
    if len(set(studies)) != len(studies):
        raise ValueError("提交文件中的 Study_id 重复")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("Subject_id", "Study_id", "Predict_class", "Probability"))
            for subject, study, values in sorted(zip(subjects, studies, probabilities)):
                for category, probability in enumerate(values, 1):
                    writer.writerow((subject, study, category, format(float(probability), ".10f")))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(studies) * CLASS_NUM


class Heartbeat:
    """自编：长时间解码和训练时每 20 秒在终端报告真实进度。"""

    def __init__(self, label, total, interval=20):
        self.label, self.total, self.interval = label, total, interval
        self.done, self.started, self.last = 0, time.monotonic(), 0.0

    def update(self, done, detail=""):
        """自编：只在达到固定间隔或阶段结束时打印，不虚构指标。"""
        self.done = done
        now = time.monotonic()
        if now - self.last >= self.interval or done == self.total:
            print(f"{self.label}: {done}/{self.total}, {now-self.started:.1f}s {detail}", flush=True)
            self.last = now
