"""
工具函数。

说明:
    课堂 CNN 没有读取比赛 CSV、按三级目录定位图片的代码，因此这些比赛
    必需且会被多个文件调用的内容统一放在 utils.py。
"""

# 导包
import csv                                      # 写 2026 官方提交文件
import math                                     # 比较阈值搜索中的 F1 浮点数
import threading                                # 修改：长时间运行时定时打印真实进度
import time                                     # 统计阶段耗时
from datetime import datetime                   # 训练记录文件名
from pathlib import Path                        # 路径处理

import numpy as np                              # 多标签向量
import pandas as pd                             # 读取主办方 CSV
from PIL import Image                           # 读取普通图片


# 2026 规程允许 JPG/PNG，实际 cxr_first 当前为 JPG。
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
CLASS_NUM = 10


class TrainingLogger:
    """来源：本项目自行编写；同时把训练信息打印到终端并保留到项目文档。"""

    # 1. 为本次训练创建唯一日志文件。
    def __init__(self, record_dir):
        """来源：本项目自行编写；按启动时间创建一份训练记录。"""

        record_dir = Path(record_dir)
        record_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        self.path = record_dir / ("训练记录_%s.log" % now.strftime("%Y%m%d_%H%M%S_%f"))
        self.lock = threading.Lock()

    # 2. 打印并立即写入磁盘，意外中断时也保留已完成轮次。
    def write(self, message):
        """来源：本项目自行编写；输出一行训练信息并以 UTF-8 追加保存。"""

        message = str(message)
        with self.lock:
            print(message, flush=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(message + "\n")


class ProgressReporter:
    """来源：本项目自行编写；慢批次期间也定时输出阶段、进度和耗时。"""

    # 1. 保存当前阶段的真实状态。
    def __init__(self, stage, total, interval=20.0, output=print):
        """来源：本项目自行编写；默认每20秒报告一次，低于用户要求的30秒。"""

        self.stage = str(stage)
        self.total = int(total)
        self.interval = float(interval)
        self.output = output
        self.completed = 0
        self.detail = ""
        self.started_at = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = None

    # 2. 启动阶段并立即打印首条信息。
    def start(self):
        """来源：本项目自行编写；启动后台心跳，避免慢批次导致终端长时间无输出。"""

        if self.thread and self.thread.is_alive():
            raise RuntimeError("进度报告器已经启动。")
        self.started_at = time.monotonic()
        self.stop_event.clear()
        self.output("%s 开始，进度: 0/%d" % (self.stage, self.total))
        self.thread = threading.Thread(target=self._run, name="progress-reporter", daemon=True)
        self.thread.start()
        return self

    # 3. 更新最近已经真实完成的数量和附加指标。
    def update(self, completed, detail=""):
        """来源：本项目自行编写；只记录调用方已经完成的数据，不估算虚假进度。"""

        with self.lock:
            self.completed = int(completed)
            self.detail = str(detail)

    # 4. 后台定时输出最近状态。
    def _run(self):
        """来源：本项目自行编写；由 start() 的守护线程调用。"""

        while not self.stop_event.wait(self.interval):
            with self.lock:
                completed, detail = self.completed, self.detail
            elapsed = time.monotonic() - self.started_at
            suffix = (", " + detail) if detail else ""
            self.output(
                "%s 进行中，进度: %d/%d%s, time: %.2fs"
                % (self.stage, completed, self.total, suffix, elapsed)
            )

    # 5. 结束阶段并回收线程。
    def stop(self):
        """来源：本项目自行编写；停止心跳线程，防止训练结束后继续打印。"""

        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=max(self.interval, 1.0) + 1.0)

    # 6. 供测试和调用方确认线程已结束。
    def is_alive(self):
        """来源：本项目自行编写；返回进度线程当前是否仍在运行。"""

        return bool(self.thread and self.thread.is_alive())


def read_image(path, image_size=None):
    """来源：本项目自行编写；读取比赛图片，并在 JPEG 解码阶段按网络尺寸降采样。"""

    # 1. 检查图片路径，数据复制不完整时直接说明具体文件。
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("图片不存在: %s" % path)
    if path.stat().st_size == 0:
        raise ValueError("图片是空文件: %s" % path)

    # 2. 修改：JPG 原图约两三千像素，先用 draft 降采样，避免完整解码后再缩小。
    try:
        with Image.open(path) as image:
            if image_size is not None:
                image_size = int(image_size)
                if image_size <= 0:
                    raise ValueError("image_size 必须大于0。")
                if path.suffix.lower() in (".jpg", ".jpeg"):
                    image.draft("RGB", (image_size, image_size))
            return image.convert("RGB").copy()
    except OSError as error:
        raise ValueError("图片无法读取或尚未复制完成: %s" % path) from error


def parse_target(value, class_num=CLASS_NUM):
    """来源：本项目自行编写；把实际 CSV 的分号标签转成固定十维 0/1 向量。"""

    # 1. 分割主办方格式，例如 "7;6;8" 表示三个阳性类别。
    text = str(value).strip()
    if not text:
        raise ValueError("Predict_class 不能为空。")
    try:
        category_ids = [int(token.strip()) for token in text.split(";")]
    except ValueError as error:
        raise ValueError("Predict_class 只能包含分号分隔的整数类别: %s" % text) from error

    # 2. 检查类别范围、重复值和 No Finding 互斥关系。
    if len(category_ids) != len(set(category_ids)):
        raise ValueError("Predict_class 中存在重复类别: %s" % text)
    invalid_ids = [category_id for category_id in category_ids if not 1 <= category_id <= class_num]
    if invalid_ids:
        raise ValueError("Predict_class 类别必须在 1-%d: %s" % (class_num, invalid_ids))
    if class_num in category_ids and len(category_ids) > 1:
        raise ValueError("类别10（No Finding）不能与其他病变类别同时出现: %s" % text)

    # 3. 类别编号从 1 开始，张量下标从 0 开始。
    target = np.zeros(class_num, dtype=np.float32)
    for category_id in category_ids:
        target[category_id - 1] = 1.0
    return target


def _find_image_path(image_root, subject_id, study_id, dicom_id):
    """来源：本项目自行编写；按真实 subject/study/dicom 三级目录寻找 JPG/PNG。"""

    # 1. Dicom_id 通常没有扩展名；若官方后来携带扩展名也直接兼容。
    image_root = Path(image_root)
    base_path = image_root / subject_id / study_id / dicom_id
    candidates = [base_path] if base_path.suffix.lower() in IMAGE_SUFFIXES else [
        base_path.with_suffix(suffix) for suffix in IMAGE_SUFFIXES
    ]

    # 2. 返回唯一存在且非空的图片。
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise FileNotFoundError("图片不存在（数据可能仍在复制）: %s" % candidates[0])
    if len(existing) > 1:
        raise ValueError("同一 Dicom_id 匹配到多个图片文件: %s" % dicom_id)
    if existing[0].stat().st_size == 0:
        raise ValueError("图片是空文件（数据可能仍在复制）: %s" % existing[0])
    return existing[0]


def load_records(csv_path, image_root, labeled=True, class_num=CLASS_NUM):
    """来源：本项目自行编写；读取官方清单并生成 ImageDataset 使用的记录。"""

    # 1. 读取 CSV，并保留 subject/study/dicom 的原始字符串和前导零。
    csv_path, image_root = Path(csv_path), Path(image_root)
    if not csv_path.is_file():
        raise FileNotFoundError("CSV 不存在: %s" % csv_path)
    if not image_root.is_dir():
        raise NotADirectoryError("图片文件夹不存在: %s" % image_root)
    data = pd.read_csv(csv_path, dtype=str)
    required_columns = ["Dicom_id", "Subject_id", "Study_id"]
    if labeled:
        required_columns.append("Predict_class")
    missing_columns = [name for name in required_columns if name not in data.columns]
    if missing_columns:
        raise ValueError("CSV 缺少列: %s" % ", ".join(missing_columns))
    if data.empty:
        raise ValueError("CSV 中没有数据: %s" % csv_path)
    if data[required_columns].isna().any().any():
        raise ValueError("CSV 的 ID 或 Predict_class 存在空值: %s" % csv_path)
    if data["Dicom_id"].duplicated().any():
        raise ValueError("CSV 中存在重复 Dicom_id: %s" % csv_path)

    # 2. 逐行构建真实图片路径和十维标签。
    records, study_owners, study_labels = [], {}, {}
    reporter = ProgressReporter("检查 %s" % csv_path.name, len(data)) if len(data) >= 100 else None
    if reporter:
        reporter.start()
    try:
        for index, row in enumerate(data.itertuples(index=False), start=1):
            dicom_id = str(row.Dicom_id).strip()
            subject_id = str(row.Subject_id).strip()
            study_id = str(row.Study_id).strip()
            if not dicom_id or not subject_id or not study_id:
                raise ValueError("CSV 的 Dicom_id/Subject_id/Study_id 不能为空。")

            owner = study_owners.setdefault(study_id, subject_id)
            if owner != subject_id:
                raise ValueError("同一 Study_id 对应多个 Subject_id: %s" % study_id)
            image_path = _find_image_path(image_root, subject_id, study_id, dicom_id)
            record = {
                "image_path": image_path,
                "subject_id": subject_id,
                "study_id": study_id,
                "dicom_id": dicom_id,
            }

            # 3. 训练/验证数据把分号标签转成十维；测试数据不伪造标签。
            if labeled:
                labels = parse_target(row.Predict_class, class_num)
                study_key = (subject_id, study_id)
                previous_labels = study_labels.setdefault(study_key, labels)
                if not np.array_equal(previous_labels, labels):
                    raise ValueError("同一 Study 的图片标签不一致: %s/%s" % study_key)
                record["labels"] = labels
            records.append(record)
            if reporter:
                reporter.update(index)
    finally:
        if reporter:
            reporter.stop()

    # 4. 返回结果，顺序与官方 CSV 完全一致。
    return records


def aggregate_study_probabilities(subject_ids, study_ids, probabilities, labels=None):
    """来源：本项目自行编写；把同一检查的多张图片概率取算术平均。"""

    # 1. 检查输入维度和长度。
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or len(probabilities) == 0:
        raise ValueError("probabilities 必须是非空二维数组。")
    if len(subject_ids) != len(study_ids) or len(subject_ids) != len(probabilities):
        raise ValueError("Subject_id、Study_id 与概率数量不一致。")
    if labels is not None:
        labels = np.asarray(labels, dtype=np.float32)
        if labels.shape != probabilities.shape:
            raise ValueError("验证标签形状必须与概率形状一致。")

    # 2. 按 CSV 首次出现顺序累计同一 (Subject_id, Study_id) 的概率。
    groups, study_owners = {}, {}
    for index, (subject_id, study_id) in enumerate(zip(subject_ids, study_ids)):
        subject_id, study_id = str(subject_id), str(study_id)
        owner = study_owners.setdefault(study_id, subject_id)
        if owner != subject_id:
            raise ValueError("同一 Study_id 对应多个 Subject_id: %s" % study_id)
        key = (subject_id, study_id)
        if key not in groups:
            groups[key] = {
                "sum": probabilities[index].astype(np.float64),
                "count": 1,
                "labels": None if labels is None else labels[index].copy(),
            }
        else:
            groups[key]["sum"] += probabilities[index]
            groups[key]["count"] += 1
            if labels is not None and not np.array_equal(groups[key]["labels"], labels[index]):
                raise ValueError("同一 Study 的验证标签不一致: %s/%s" % key)

    # 3. 计算平均值，并保留患者、检查和真实标签。
    result_subjects, result_studies, result_probabilities, result_labels = [], [], [], []
    for (subject_id, study_id), group in groups.items():
        result_subjects.append(subject_id)
        result_studies.append(study_id)
        result_probabilities.append(group["sum"] / group["count"])
        if labels is not None:
            result_labels.append(group["labels"])
    return {
        "subject_ids": result_subjects,
        "study_ids": result_studies,
        "probabilities": np.asarray(result_probabilities, dtype=np.float32),
        "labels": None if labels is None else np.asarray(result_labels, dtype=np.float32),
    }


def _binary_auc(y_true, y_score):
    """来源：本项目自行编写；用平均秩公式计算单类别 ROC-AUC，正确处理并列概率。"""

    # 1. 按分数升序排列并为并列项分配平均秩。
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    # 2. Mann-Whitney U 与 ROC-AUC 等价。
    positive = y_true == 1
    positive_num = int(positive.sum())
    negative_num = len(y_true) - positive_num
    if positive_num == 0 or negative_num == 0:
        raise ValueError("AUC 类别必须同时包含正样本和负样本。")
    rank_sum = ranks[positive].sum()
    return float(
        (rank_sum - positive_num * (positive_num + 1) / 2.0)
        / (positive_num * negative_num)
    )


def _binary_f1(truth, prediction):
    """来源：本项目自行编写；计算单个类别的 F1。"""

    true_positive = int((truth & prediction).sum())
    false_positive = int((~truth & prediction).sum())
    false_negative = int((truth & ~prediction).sum())
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2 * true_positive / denominator


def find_best_f1_thresholds(labels, probabilities):
    """来源：本项目自行编写；只用验证集为每个类别搜索最大 F1 阈值。"""

    labels = np.asarray(labels, dtype=np.float32)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if labels.shape != probabilities.shape or labels.ndim != 2 or len(labels) == 0:
        raise ValueError("labels 与 probabilities 必须是同形状的非空二维数组。")

    thresholds, f1_values = [], []
    for index in range(labels.shape[1]):
        truth = labels[:, index] == 1
        scores = probabilities[:, index]
        candidates = np.unique(
            np.concatenate(([0.5], np.clip(scores, 1e-6, 1.0 - 1e-6)))
        )
        best_threshold, best_f1 = 0.5, -1.0
        for candidate in candidates:
            current_f1 = _binary_f1(truth, scores >= candidate)
            if current_f1 > best_f1 + 1e-12 or (
                math.isclose(current_f1, best_f1, rel_tol=0.0, abs_tol=1e-12)
                and abs(float(candidate) - 0.5) < abs(best_threshold - 0.5)
            ):
                best_threshold, best_f1 = float(candidate), current_f1
        thresholds.append(best_threshold)
        f1_values.append(best_f1)
    return thresholds, f1_values


def calibrate_probabilities(probabilities, class_thresholds):
    """来源：本项目自行编写；把验证阈值单调映射到0.5，同时保持类别内排序。"""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    thresholds = np.asarray(class_thresholds, dtype=np.float32)
    if probabilities.ndim != 2 or thresholds.shape != (probabilities.shape[1],):
        raise ValueError("class_thresholds 数量必须与概率类别数一致。")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities 必须是 [0,1] 内的有限数。")
    if not np.isfinite(thresholds).all() or (thresholds <= 0).any() or (thresholds >= 1).any():
        raise ValueError("class_thresholds 必须是 (0,1) 内的有限数。")

    # 修改：分界点以下映射到[0,0.5]，以上映射到[0.5,1]；AUC排序不变。
    lower = 0.5 * probabilities / thresholds
    upper = 0.5 + 0.5 * (probabilities - thresholds) / (1.0 - thresholds)
    return np.where(probabilities < thresholds, lower, upper).astype(np.float32)


def calculate_metrics(labels, probabilities, threshold=0.5):
    """来源：本项目自行编写；计算规程要求的 Study 级 Macro-AUC/Macro-F1。"""

    # 1. 检查标签和概率。
    labels = np.asarray(labels, dtype=np.float32)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if labels.shape != probabilities.shape or labels.ndim != 2 or len(labels) == 0:
        raise ValueError("labels 与 probabilities 必须是同形状的非空二维数组。")
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("labels 只能包含 0 或 1。")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities 必须是 [0,1] 内的有限数。")

    # 2. 只对同时有正、负样本的类别计算 AUC。
    auc_values, valid_classes, excluded_classes = [], [], []
    for index in range(labels.shape[1]):
        unique_values = np.unique(labels[:, index])
        if len(unique_values) < 2:
            excluded_classes.append(index + 1)
            continue
        auc_values.append(_binary_auc(labels[:, index], probabilities[:, index]))
        valid_classes.append(index + 1)

    # 3. 逐类别计算 F1，再计算全部标签判断的准确率。
    predictions = probabilities >= float(threshold)
    f1_values = []
    for index in range(labels.shape[1]):
        truth = labels[:, index] == 1
        prediction = predictions[:, index]
        f1_values.append(_binary_f1(truth, prediction))

    # 4. 修改：验证集逐类搜索阈值，供保存模型时完成单调概率校准。
    calibration_thresholds, calibrated_f1_values = find_best_f1_thresholds(
        labels, probabilities
    )

    return {
        "macro_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
        "macro_f1": float(np.mean(f1_values)),
        "accuracy": float((predictions == (labels == 1)).mean()),
        "positive_prediction_counts": [
            int(predictions[:, index].sum()) for index in range(labels.shape[1])
        ],
        "calibration_thresholds": calibration_thresholds,
        "calibrated_macro_f1": float(np.mean(calibrated_f1_values)),
        "calibrated_positive_prediction_counts": [
            int((probabilities[:, index] >= calibration_thresholds[index]).sum())
            for index in range(labels.shape[1])
        ],
        "valid_auc_classes": valid_classes,
        "excluded_auc_classes": excluded_classes,
    }


def write_submission_csv(
    subject_ids,
    study_ids,
    probabilities,
    output_csv,
    category_ids=None,
):
    """来源：本项目自行编写；为每个 Study 写出 1-10 类完整概率。"""

    # 1. 检查 Study 级概率和类别编号。
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or len(probabilities) == 0:
        raise ValueError("提交 probabilities 必须是非空二维数组。")
    if len(subject_ids) != len(study_ids) or len(subject_ids) != len(probabilities):
        raise ValueError("提交 ID 与概率数量不一致。")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("提交概率必须是 [0,1] 内的有限数。")
    category_ids = list(category_ids or range(1, probabilities.shape[1] + 1))
    if len(category_ids) != probabilities.shape[1] or len(set(category_ids)) != len(category_ids):
        raise ValueError("category_ids 必须与模型输出维度一一对应。")
    if category_ids != list(range(1, CLASS_NUM + 1)):
        raise ValueError("2026 胸片赛题要求 category_ids 固定为1-10。")

    # 2. 修改：测评机会检查每个 Study 的1-10类是否完整，不能按0.5阈值删行。
    # 阈值只用于 Macro-F1；提交文件必须保留十类连续概率供 Macro-AUC 评分。
    result_rows, seen_studies = [], set()
    for subject_id, study_id, probability in zip(subject_ids, study_ids, probabilities):
        subject_id, study_id = str(subject_id), str(study_id)
        study_key = (subject_id, study_id)
        if study_key in seen_studies:
            raise ValueError("提交输入包含重复 Study: %s/%s" % study_key)
        seen_studies.add(study_key)
        for index in range(len(category_ids)):
            result_rows.append(
                (subject_id, study_id, int(category_ids[index]), float(probability[index]))
            )

    # 3. 写出前再次检查行数，防止以后修改时重新出现类别缺失。
    expected_rows = len(seen_studies) * CLASS_NUM
    if len(result_rows) != expected_rows:
        raise RuntimeError(
            "提交结果不完整：应有%d行，实际%d行。" % (expected_rows, len(result_rows))
        )

    # 4. 按患者、检查、类别稳定排序，使用 UTF-8 且不写 DataFrame 索引。
    result_rows.sort(key=lambda row: (row[0], row[1], row[2]))
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        for subject_id, study_id, category_id, probability in result_rows:
            writer.writerow(
                [subject_id, study_id, category_id, "%.8f" % probability]
            )
    return len(result_rows)
