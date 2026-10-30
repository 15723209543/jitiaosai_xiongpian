"""
工具函数。

说明:
    课堂 CNN 没有读取比赛 CSV、按三级目录定位图片的代码，因此这些比赛
    必需且会被多个文件调用的内容统一放在 utils.py。
"""

# 导包
import csv                                      # 写 2026 官方提交文件
import os                                       # 训练参数环境变量
import re                                       # 校验实验名称
import threading                                # 修改：长时间运行时定时打印真实进度
import time                                     # 统计阶段耗时
from datetime import datetime                   # 训练记录文件名
from pathlib import Path                        # 路径处理

import numpy as np                              # 多标签向量
import pandas as pd                             # 读取主办方 CSV
import torch                                    # 多标签非对称损失
import torch.nn as nn                           # 损失模块
from PIL import Image                           # 读取普通图片


# 2026 规程允许 JPG/PNG，实际 cxr_first 当前为 JPG。
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
CLASS_NUM = 10


def parse_gpu_memory_fraction(value):
    """解析本进程 CUDA 显存分配比例上限。"""
    if value is None or value == "":
        return None
    try:
        fraction = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CXR_GPU_MEMORY_FRACTION 必须是 (0,1] 内的数字。") from error
    if not 0 < fraction <= 1:
        raise ValueError("CXR_GPU_MEMORY_FRACTION 必须位于 (0,1]。")
    return fraction


def parse_min_free_gpu_mb(value):
    try:
        amount = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CXR_MIN_FREE_GPU_MB 必须是非负整数。") from error
    if amount < 0:
        raise ValueError("CXR_MIN_FREE_GPU_MB 必须是非负整数。")
    return amount

# 修改：规程的 code/ 仅有四份 Python 文件，原 settings.py 的必要配置归入工具文件。
ARCHITECTURE = os.environ.get("CXR_FIRST_ARCH", "densenet121").lower()
EXPERIMENT_NAME = "dual_%s_efficientnet_b0" % ARCHITECTURE
SECOND_ARCHITECTURE = "efficientnet_b0"
STEM = "standard"
IMAGE_SIZE = 224
BATCH_SIZE = int(os.environ.get("CXR_BATCH_SIZE", "16"))
NUM_WORKERS = int(os.environ.get("CXR_NUM_WORKERS", "2"))
NUM_THREADS = int(os.environ.get("CXR_NUM_THREADS", str(min(8, os.cpu_count() or 1))))
GPU_MEMORY_FRACTION = parse_gpu_memory_fraction(os.environ.get("CXR_GPU_MEMORY_FRACTION"))
MIN_FREE_GPU_MB = parse_min_free_gpu_mb(os.environ.get("CXR_MIN_FREE_GPU_MB", "0"))
EPOCHS = int(os.environ.get("CXR_EPOCHS", "10"))
LEARNING_RATE = 3e-5
SECOND_LEARNING_RATE = 3e-4
SECOND_FEATURE_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
LOSS = os.environ.get("CXR_LOSS", "asymmetric").lower()
AUGMENT = True
USE_AMP = True
GRADIENT_CLIP_NORM = 5.0
EARLY_STOPPING_PATIENCE = 10
THRESHOLD = 0.5
SEED = 0

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", EXPERIMENT_NAME):
    raise ValueError("EXPERIMENT_NAME 只能包含字母、数字、下划线、点和连字符。")
if ARCHITECTURE not in {"resnet18", "densenet121"}:
    raise ValueError("CXR_FIRST_ARCH 必须为 resnet18 或 densenet121。")
if STEM not in {"standard", "small"} or LOSS not in {"bce", "weighted_bce", "asymmetric", "cb_asymmetric"}:
    raise ValueError("STEM 必须为 standard/small，CXR_LOSS 必须为 bce/weighted_bce/asymmetric/cb_asymmetric。")
if IMAGE_SIZE < 32 or BATCH_SIZE < 2 or NUM_WORKERS < 0 or NUM_THREADS < 1 or EPOCHS < 1:
    raise ValueError("输入尺寸至少32，批量至少2，进程数非负，线程数和轮数大于0。")
if not 0 <= DROPOUT < 1 or not 0 < THRESHOLD < 1:
    raise ValueError("DROPOUT 必须位于 [0,1)，THRESHOLD 必须位于 (0,1)。")
if LEARNING_RATE <= 0 or SECOND_LEARNING_RATE <= 0 or SECOND_FEATURE_LEARNING_RATE <= 0 or WEIGHT_DECAY < 0 or GRADIENT_CLIP_NORM <= 0 or EARLY_STOPPING_PATIENCE < 4:
    raise ValueError("学习率和梯度上限必须大于0，权重衰减非负，早停耐心至少4轮。")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION_DIR = Path(__file__).resolve().parents[1]


def resolve_data_root(project_root=PROJECT_ROOT):
    """来源：原 settings.py；只定位与 submission 同级的官方数据目录。"""
    project_root = Path(project_root)
    override = os.environ.get("CXR_DATA_ROOT")
    if override:
        data_path = Path(override).expanduser()
        return (data_path if data_path.is_absolute() else project_root / data_path).resolve()
    for candidate in (project_root / "cxr_first", project_root / "dataset"):
        if all((candidate / name).is_file() for name in ("train.csv", "valid.csv", "test.csv")):
            return candidate
    return project_root / "cxr_first"


DATA_ROOT = resolve_data_root()
MODEL_DIR = SUBMISSION_DIR / "model"
MODEL_PATH = MODEL_DIR / "best_dual_model.pth"
CONFIG_PATH = MODEL_DIR / "dual_config.json"
LEGACY_MODEL_PATH = MODEL_DIR / "best_model.pth"
LEGACY_CONFIG_PATH = MODEL_DIR / "config.json"
OUTPUT_CSV = SUBMISSION_DIR / "submission.csv"
RECORD_DIR = PROJECT_ROOT / "项目文档" / "训练记录" / EXPERIMENT_NAME
PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_URL = "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"
PRETRAIN_SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
RESNET_PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "resnet18-f37072fd.pth"
RESNET_PRETRAIN_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
RESNET_PRETRAIN_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
DENSENET_PRETRAIN_PATH = SUBMISSION_DIR / "pretrain_model" / "densenet121-a639ec97.pth"
DENSENET_PRETRAIN_URL = "https://download.pytorch.org/models/densenet121-a639ec97.pth"
DENSENET_PRETRAIN_SHA256 = "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395"
# 修改：默认试训 DenseNet121；只有显式 resume 且已有同架构 PTH 才续训。
FIRST_INIT = os.environ.get("CXR_FIRST_INIT", os.environ.get("CXR_RESNET_INIT", "imagenet")).lower()
FIRST_FEATURE_LEARNING_RATE = 1e-5
FIRST_HEAD_LEARNING_RATE = 3e-4
if FIRST_INIT not in {"imagenet", "resume"}:
    raise ValueError("CXR_FIRST_INIT 只能为 imagenet 或 resume。")


def is_lfs_pointer(path):
    """识别尚未下载实际权重的 Git LFS 文本指针。"""
    with Path(path).open("rb") as file:
        return file.read(128).startswith(b"version https://git-lfs.github.com/spec/v1\n")


def class_balanced_positive_weights(records, beta=0.9995):
    """按唯一 Study 的阳性数计算 effective-number 权重，避免多视图重复计数。"""
    if not 0 <= beta < 1:
        raise ValueError("beta 必须位于 [0,1)。")
    by_study = {}
    for record in records:
        key = (record["subject_id"], record["study_id"])
        labels = torch.as_tensor(record["labels"], dtype=torch.float64)
        if key in by_study and not torch.equal(by_study[key], labels):
            raise ValueError("同一 Study 的标签不一致。")
        by_study[key] = labels
    if not by_study:
        raise ValueError("训练记录不能为空。")
    counts = torch.stack(list(by_study.values())).sum(dim=0)
    if (counts <= 0).any():
        raise ValueError("类别平衡损失要求每类至少有一个阳性 Study。")
    effective = (1 - beta ** counts) / (1 - beta) if beta else counts.new_ones(counts.shape)
    weights = (1 / effective)
    return (weights / weights.mean()).float()


class AsymmetricLoss(nn.Module):
    """来源：ICCV 2021《Asymmetric Loss for Multi-Label Classification》；负类较强聚焦。"""

    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8, pos_weight=None):
        """来源：论文官方实现参数；只设固定训练超参，不读取验证/测试数据。"""
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps
        if pos_weight is not None:
            weight = torch.as_tensor(pos_weight, dtype=torch.float32)
            if weight.ndim != 1 or not torch.isfinite(weight).all() or (weight <= 0).any():
                raise ValueError("pos_weight 必须是一维正有限向量。")
            self.register_buffer("pos_weight", weight)
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        """来源：论文的正负类非对称聚焦；修改为逐标签平均以沿用当前学习率。"""
        probabilities = torch.sigmoid(logits.float())
        targets = targets.float()
        positive = probabilities.clamp(min=self.eps)
        negative = (1 - probabilities + self.clip).clamp(min=self.eps, max=1)
        with torch.no_grad():
            weights = targets * (1 - positive).pow(self.gamma_pos) + \
                (1 - targets) * (1 - negative).pow(self.gamma_neg)
        positive_term = targets * positive.log()
        if self.pos_weight is not None:
            positive_term = positive_term * self.pos_weight.to(logits.device)
        log_likelihood = positive_term + (1 - targets) * negative.log()
        return -(weights * log_likelihood).mean()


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
    def __init__(self, stage, total, interval=20.0, output=print, initial_detail=""):
        """来源：本项目自行编写；默认每20秒报告一次，低于用户要求的30秒。"""

        self.stage = str(stage)
        self.total = int(total)
        self.interval = float(interval)
        self.output = output
        self.completed = 0
        self.detail = str(initial_detail)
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
        suffix = (", " + self.detail) if self.detail else ""
        self.output("%s 开始，进度: 0/%d%s" % (self.stage, self.total, suffix))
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
    per_class_auc = []
    for index in range(labels.shape[1]):
        unique_values = np.unique(labels[:, index])
        if len(unique_values) < 2:
            excluded_classes.append(index + 1)
            per_class_auc.append(None)
            continue
        auc_values.append(_binary_auc(labels[:, index], probabilities[:, index]))
        per_class_auc.append(auc_values[-1])
        valid_classes.append(index + 1)

    # 3. 逐类别计算 F1，再计算全部标签判断的准确率。
    predictions = probabilities >= float(threshold)
    f1_values = []
    for index in range(labels.shape[1]):
        truth = labels[:, index] == 1
        prediction = predictions[:, index]
        true_positive = int((truth & prediction).sum())
        false_positive = int((~truth & prediction).sum())
        false_negative = int((truth & ~prediction).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(0.0 if denominator == 0 else 2 * true_positive / denominator)

    return {
        "macro_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
        "macro_f1": float(np.mean(f1_values)),
        "accuracy": float((predictions == (labels == 1)).mean()),
        "per_class_auc": per_class_auc,
        "per_class_f1": f1_values,
        "valid_auc_classes": valid_classes,
        "excluded_auc_classes": excluded_classes,
    }


def choose_blend_weight(labels, model_a, model_b, threshold=0.5):
    """来源：本项目自行编写；在 Study 级验证概率上以 Macro-AUC 选择双模型融合权重。"""

    labels = np.asarray(labels, dtype=np.float32)
    model_a = np.asarray(model_a, dtype=np.float32)
    model_b = np.asarray(model_b, dtype=np.float32)
    if labels.ndim != 2 or labels.shape != model_a.shape or labels.shape != model_b.shape:
        raise ValueError("双模型验证概率与 Study 标签必须是同形状的二维数组。")
    best_weight, best_metrics, best_score = None, None, (-float("inf"), -float("inf"))
    # 修改：允许弱模型仅占5%，避免必须给未收敛的第二模型20%权重。
    for weight in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
        probabilities = weight * model_a + (1.0 - weight) * model_b
        metrics = calculate_metrics(labels, probabilities, threshold)
        score = (metrics["macro_auc"], -abs(weight - 0.5))
        if np.isfinite(score[0]) and score > best_score:
            best_weight, best_metrics, best_score = weight, metrics, score
    if best_weight is None:
        raise ValueError("验证集所有类别都缺少正/负样本，无法选择融合权重。")
    return best_weight, best_metrics


def write_submission_csv(
    subject_ids,
    study_ids,
    probabilities,
    output_csv,
    threshold=0.5,
    category_ids=None,
):
    """来源：本项目自行编写；为每个 Study 写出类别1-10的完整概率。"""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or len(probabilities) == 0 or probabilities.shape[1] != CLASS_NUM:
        raise ValueError("提交 probabilities 必须是非空的十列二维数组。")
    if len(subject_ids) != len(study_ids) or len(study_ids) != len(probabilities):
        raise ValueError("提交 ID 与概率数量不一致。")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("提交概率必须是 [0,1] 内的有限数。")
    category_ids = list(range(1, CLASS_NUM + 1)) if category_ids is None else list(category_ids)
    if len(category_ids) != CLASS_NUM or set(category_ids) != set(range(1, CLASS_NUM + 1)):
        raise ValueError("category_ids 必须完整包含类别编号1-10，且不能重复。")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold 必须是 [0,1] 内的有限数。")
    result_rows, seen_studies = [], set()
    for subject_id, study_id, probability in zip(subject_ids, study_ids, probabilities):
        subject_id, study_id = str(subject_id).strip(), str(study_id).strip()
        if not subject_id or not study_id:
            raise ValueError("Subject_id 和 Study_id 不能为空。")
        if study_id in seen_studies:
            raise ValueError("提交输入包含重复 Study_id: %s" % study_id)
        seen_studies.add(study_id)
        # 提交文件保存十类原始概率；每个 Study 固定输出1-10类共十行。
        for index, category_id in enumerate(category_ids):
            result_rows.append(
                (subject_id, study_id, int(category_id), float(probability[index]))
            )

    result_rows.sort(key=lambda row: (row[0], row[1], row[2]))
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        columns = ["Subject_id", "Study_id", "Predict_class", "Probability"]
        writer.writerow(columns)
        for subject_id, study_id, category_id, probability in result_rows:
            row = [subject_id, study_id, category_id, "%.8f" % probability]
            writer.writerow(row)
    return len(result_rows)
