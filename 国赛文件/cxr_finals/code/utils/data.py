"""数据加载、多数据集合并、按患者多标签均衡 K 折划分、统一预处理与 StudyDataset。"""

import csv
import os
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import (
    ColorJitter,
    Compose,
    GaussianBlur,
    Normalize,
    RandomAffine,
    RandomApply,
    RandomErasing,
    ToTensor,
)

CLASS_NUM = 10
EVAL_CLASS_NUM = 9  # 国赛仅对 1~9 类计分，第 10 类不入指标但仍需预测输出
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MEAN_255 = IMAGENET_MEAN * 255.0
_INV_STD_255 = 1.0 / (IMAGENET_STD * 255.0)


def parse_pair_arg(text):
    """解析 '<csv_path>:<image_dir>' 或 '<csv_path>::<image_dir>'。"""
    parts = text.split("::") if "::" in text else text.rsplit(":", 1)
    if len(parts) != 2:
        raise ValueError(f"数据对格式应为 <csv_path>:<image_dir>，实际：{text!r}")
    return Path(parts[0]).expanduser().resolve(), Path(parts[1]).expanduser().resolve()


def _is_labeled_meta_csv(csv_path):
    """判断 CSV 是否为带标签的官方 train/valid 元数据表（自动跳过 test/submission 等无标签表）。"""
    name = csv_path.name.lower()
    if "test" in name or "submission" in name or "metrics" in name:
        return False
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
    except Exception:
        return False
    if not header:
        return False
    cols = {c.strip() for c in header}
    return {"Dicom_id", "Subject_id", "Study_id", "Predict_class"}.issubset(cols)


def _match_image_dir_for_csv(csv_path, data_dir):
    """为自动发现的 CSV 匹配对应的图片根目录。"""
    parent = csv_path.parent
    stem = csv_path.stem
    stem_l = stem.lower()
    candidates = [parent / stem]
    if "train" in stem_l:
        candidates.extend([parent / "train", parent / "train_images", parent / "images"])
    elif "val" in stem_l:
        candidates.extend([parent / "valid", parent / "val", parent / "valid_images", parent / "images"])
    candidates.append(parent)
    candidates.append(data_dir)
    for cand in candidates:
        if cand.is_dir():
            # 确认目录下存在至少一张图片
            for _dp, _dn, fns in os.walk(cand):
                if any(Path(fn).suffix.lower() in IMAGE_EXTS for fn in fns):
                    return cand.resolve()
    return None


def discover_labeled_pairs(data_dir, split_filter=None):
    """自动扫描 data/ 目录，发现所有官方有标签 (csv_path, image_dir) 对。

    支持任意摆放方式：
    - 直接放在 data/ 下：data/train.csv + data/train/ + data/valid.csv + data/valid/
    - 分省赛/国赛子目录：data/old/train.csv + data/new/train.csv + ...
    split_filter: None（全部 train+valid），或 "valid"（仅匹配文件名含 val/valid 的表）。
    """
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        return []
    pairs = []
    for csv_path in sorted(data_dir.rglob("*.csv")):
        parts_lower = {p.lower() for p in csv_path.parts}
        if parts_lower & {"cxr_finals", "cxr_national", "官网提交压缩包", "上传官网压缩包", "省赛文件", "work_dirs", "output", "out"}:
            continue
        if not _is_labeled_meta_csv(csv_path):
            continue
        if split_filter == "valid" and "val" not in csv_path.stem.lower():
            continue
        if split_filter == "train" and "train" not in csv_path.stem.lower():
            continue
        img_dir = _match_image_dir_for_csv(csv_path, data_dir)
        if img_dir is not None:
            pairs.append((csv_path.resolve(), img_dir))
    return pairs


def parse_target(text):
    """解析分号分隔多标签字符串（1~10），并校验第 10 类互斥约束。"""
    tokens = [tok.strip() for tok in str(text).strip().split(";") if tok.strip()]
    if not tokens:
        raise ValueError(f"标签为空：{text!r}")
    try:
        classes = [int(tok) for tok in tokens]
    except ValueError as err:
        raise ValueError(f"标签格式非法：{text!r}") from err
    if len(set(classes)) != len(classes) or any(not 1 <= c <= CLASS_NUM for c in classes):
        raise ValueError(f"标签重复或超出 1~10：{text!r}")
    if 10 in classes and len(classes) > 1:
        raise ValueError(f"第 10 类不能与其他疾病类别同时出现：{text!r}")
    target = np.zeros(CLASS_NUM, dtype=np.float32)
    target[np.asarray(classes, dtype=np.int64) - 1] = 1.0
    return target


def build_image_index(image_dir):
    """递归扫描图像目录，建立末三段相对路径索引（兼容多一层子目录）与文件名主干索引。"""
    image_dir = Path(image_dir)
    by_rel_stem = {}
    by_name = {}
    for dirpath, _dirnames, filenames in os.walk(image_dir):
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = p.relative_to(image_dir)
            parts = rel.with_suffix("").parts
            key = (
                "/".join(parts[-3:]).lower()
                if len(parts) >= 3
                else rel.with_suffix("").as_posix().lower()
            )
            by_rel_stem.setdefault(key, p)
            by_name.setdefault(p.stem.lower(), []).append(p)
    return by_rel_stem, by_name


def _resolve_image_path(image_dir, subject, study, dicom, index):
    stem = Path(dicom).stem
    base = image_dir / subject / study / dicom
    candidates = (
        [base]
        if base.suffix.lower() in IMAGE_EXTS
        else [base.with_suffix(ext) for ext in (".jpg", ".jpeg", ".png")]
    )
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand

    by_rel_stem, by_name = index
    hit = by_rel_stem.get(f"{subject}/{study}/{stem}".lower())
    if hit is not None and hit.is_file() and hit.stat().st_size > 0:
        return hit

    cands = [p for p in by_name.get(stem.lower(), []) if p.is_file() and p.stat().st_size > 0]
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(f"无法唯一定位图片：{image_dir}/{subject}/{study}/{dicom}")


def load_records(csv_path, image_dir, labeled=True):
    """读取单个官方 CSV 及对应图像目录，校验 ID 唯一性与同 Study 标签一致性。"""
    csv_path, image_dir = Path(csv_path), Path(image_dir)
    if not csv_path.is_file() or not image_dir.is_dir():
        raise FileNotFoundError(f"缺少 CSV 或图片目录：{csv_path} / {image_dir}")
    index = build_image_index(image_dir)
    records, seen, owners, labels_by_study = [], set(), {}, {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Dicom_id", "Subject_id", "Study_id"}
        if labeled:
            required.add("Predict_class")
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(f"{csv_path} 缺少必需列：{missing}")
        for row in reader:
            dicom = str(row.get("Dicom_id") or "").strip()
            subject = str(row.get("Subject_id") or "").strip()
            study = str(row.get("Study_id") or "").strip()
            if not dicom or not subject or not study or dicom in seen:
                raise ValueError(f"空 ID 或重复 Dicom_id：{dicom!r}")
            seen.add(dicom)
            if study in owners and owners[study] != subject:
                raise ValueError(f"Study_id 对应多个 Subject_id：{study}")
            owners[study] = subject
            img_path = _resolve_image_path(image_dir, subject, study, dicom, index)
            rec = {
                "path": img_path,
                "subject": subject,
                "study": study,
                "dicom": dicom,
                "view": str(row.get("ViewPosition") or "").strip().upper(),
            }
            if labeled:
                target = parse_target(row.get("Predict_class", ""))
                if study in labels_by_study and not np.array_equal(labels_by_study[study], target):
                    raise ValueError(f"同一 Study 的图片标签不一致：{study}")
                labels_by_study[study] = target
                rec["labels"] = target
            records.append(rec)
    if not records:
        raise ValueError(f"CSV 没有有效图片记录：{csv_path}")
    return records


def load_multi_records(pairs, labeled=True):
    """合并多组官方 (csv_path, image_dir)（例如省赛 + 国赛新增 train/valid），自动去重与一致性校验。"""
    merged, seen_dicoms, owners, labels_by_study = [], set(), {}, {}
    for csv_path, image_dir in pairs:
        for rec in load_records(csv_path, image_dir, labeled=labeled):
            dicom = rec["dicom"]
            if dicom in seen_dicoms:
                continue
            seen_dicoms.add(dicom)
            study, subject = rec["study"], rec["subject"]
            if study in owners and owners[study] != subject:
                raise ValueError(f"合并数据时 Study_id 所属患者冲突：{study}")
            owners[study] = subject
            if labeled:
                if study in labels_by_study and not np.array_equal(labels_by_study[study], rec["labels"]):
                    raise ValueError(f"合并数据时同一 Study 标签不一致：{study}")
                labels_by_study[study] = rec["labels"]
            merged.append(rec)
    if not merged:
        raise ValueError("合并后无任何有效数据记录")
    return merged


def group_records(records):
    """按 (Subject_id, Study_id) 聚合全部视图，并按 (view, dicom) 确定性排序。"""
    groups = OrderedDict()
    for rec in records:
        key = (rec["subject"], rec["study"])
        if key not in groups:
            groups[key] = {
                "subject": key[0],
                "study": key[1],
                "views": [],
                "labels": rec.get("labels"),
            }
        groups[key]["views"].append(rec)
    for grp in groups.values():
        grp["views"].sort(key=lambda item: (item["view"], item["dicom"]))
    return list(groups.values())


def patient_group_folds(groups, n_splits=3, seed=2026):
    """按 Subject_id 患者分组的多标签均衡 K 折划分（杜绝跨折患者泄漏）。

    使用边际代价增量 ΔE = E(new) - E(old) 分配患者，保证每一折在 1~9 类罕见正例数
    与总 Study 数上高度均衡，且同患者所有 Study 必在同一折内。
    """
    if n_splits < 2 or not groups:
        raise ValueError("折数至少为 2，且数据不能为空")
    by_subject = {}
    for grp in groups:
        by_subject.setdefault(grp["subject"], []).append(grp)
    if len(by_subject) < n_splits:
        raise ValueError(f"患者数 ({len(by_subject)}) 小于折数 ({n_splits})")

    all_labels = np.stack([g["labels"][:EVAL_CLASS_NUM] for g in groups], axis=0)
    class_totals = all_labels.sum(axis=0)
    total_studies = len(groups)

    rng = np.random.default_rng(seed)
    subjects = list(by_subject.keys())
    rng.shuffle(subjects)

    subj_pos = {}
    inv_freq = 1.0 / np.maximum(class_totals, 1.0)
    for sid in subjects:
        s_labels = np.stack([g["labels"][:EVAL_CLASS_NUM] for g in by_subject[sid]], axis=0)
        subj_pos[sid] = s_labels.sum(axis=0)

    subjects.sort(
        key=lambda sid: (float((subj_pos[sid] * inv_freq).sum()), len(by_subject[sid])),
        reverse=True,
    )

    bins = [[] for _ in range(n_splits)]
    fold_sizes = np.zeros(n_splits, dtype=np.float64)
    fold_class_counts = np.zeros((n_splits, EVAL_CLASS_NUM), dtype=np.float64)
    target_size = total_studies / n_splits
    target_class = class_totals / n_splits
    denom_cls = np.maximum(target_class, 1.0)
    denom_size = max(target_size, 1.0)

    for sid in subjects:
        s_pos = subj_pos[sid]
        s_size = len(by_subject[sid])
        best_fold = 0
        best_delta = float("inf")
        for f in range(n_splits):
            old_cls = fold_class_counts[f]
            new_cls = old_cls + s_pos
            cls_delta = float(
                np.sum(((new_cls - target_class) / denom_cls) ** 2)
                - np.sum(((old_cls - target_class) / denom_cls) ** 2)
            )
            old_size = fold_sizes[f]
            new_size = old_size + s_size
            size_delta = (
                ((new_size - target_size) / denom_size) ** 2
                - ((old_size - target_size) / denom_size) ** 2
            )
            delta = cls_delta + 2.0 * size_delta
            if delta < best_delta - 1e-12:
                best_delta = delta
                best_fold = f
        bins[best_fold].extend(by_subject[sid])
        fold_sizes[best_fold] += s_size
        fold_class_counts[best_fold] += s_pos

    seen_subjects = set()
    for f_idx, fold in enumerate(bins):
        if not fold:
            raise ValueError(f"第 {f_idx} 折为空")
        fold_subjects = {g["subject"] for g in fold}
        if seen_subjects & fold_subjects:
            raise ValueError(f"第 {f_idx} 折存在患者重叠泄漏")
        seen_subjects |= fold_subjects
        targets = np.stack([g["labels"][:EVAL_CLASS_NUM] for g in fold], axis=0)
        if np.any(targets.sum(axis=0) == 0) or np.any(targets.sum(axis=0) == len(fold)):
            raise ValueError(f"第 {f_idx} 折在 1~9 类中存在全阳或全阴类别，请调整折数或随机种子")
    return bins


def _resize_antialiased_bgr(img_bgr, size=384):
    """带抗混叠的快速缩放：先 2x pyrDown 降采样再使用 INTER_AREA，消除直接 INTER_LINEAR 的混叠降分。"""
    h, w = img_bgr.shape[:2]
    thresh = int(size * 2.8)
    while min(h, w) >= thresh:
        img_bgr = cv2.pyrDown(img_bgr)
        h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (size, size), interpolation=interp)


def read_image_pil(path, size=384):
    """使用 libjpeg draft 降采样解码并抗混叠双线性缩放到 (size, size) RGB PIL.Image，比全分辨率解码快 3~4 倍。"""
    with Image.open(path) as img:
        if img.format == "JPEG":
            img.draft("RGB", (size, size))
        rgb = img.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
        return rgb


def read_image_rgb(path, size=384):
    """读取并抗混叠缩放到 (size, size) RGB uint8。"""
    return np.asarray(read_image_pil(path, size=size), dtype=np.uint8)


def preprocess_bgr_u8(img_bgr, size=384):
    """单张 BGR 图像 -> (size, size, 3) uint8 RGB（将 float32 归一化移至 GPU 执行，减少 4x 拷贝开销）。"""
    img = _resize_antialiased_bgr(img_bgr, size=size)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_bgr(img_bgr, size=384):
    """单张 BGR 图像 -> (3, size, size) float32 ImageNet 归一化张量（逐图独立、确定性）。"""
    img = _resize_antialiased_bgr(img_bgr, size=size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = (img.astype(np.float32) - _MEAN_255) * _INV_STD_255
    return np.ascontiguousarray(img.transpose(2, 0, 1))


class StudyDataset(Dataset):
    """Study 级多标签数据集：训练期随机增强（每 Study 最多采样 max_train_views 张），验证期确定性全视图。"""

    def __init__(self, groups, train=False, size=384, max_train_views=2, random_erasing_p=0.0, aug_strength="default"):
        self.groups = list(groups)
        self.train = bool(train)
        self.size = int(size)
        self.max_train_views = int(max_train_views)
        if not self.groups:
            raise ValueError("StudyDataset 不能为空")

        ops = []
        if self.train:
            if str(aug_strength).lower() == "strong":
                ops.extend([
                    RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.88, 1.08)),
                    ColorJitter(brightness=0.2, contrast=0.2),
                    RandomApply([GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
                ])
                if random_erasing_p <= 0:
                    random_erasing_p = 0.25
            else:
                ops.extend([
                    RandomAffine(degrees=7, translate=(0.02, 0.02), scale=(0.95, 1.05)),
                    ColorJitter(brightness=0.1, contrast=0.1),
                ])
        ops.extend([
            ToTensor(),
            Normalize(tuple(IMAGENET_MEAN.tolist()), tuple(IMAGENET_STD.tolist())),
        ])
        if self.train and random_erasing_p > 0:
            ops.append(RandomErasing(p=random_erasing_p, scale=(0.02, 0.14), ratio=(0.3, 3.3)))
        self.transform = Compose(ops)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index]
        views = (
            sorted(group["views"], key=lambda item: item["dicom"])
            if not self.train
            else list(group["views"])
        )
        if self.train and len(views) > self.max_train_views:
            chosen = torch.randperm(len(views))[: self.max_train_views].tolist()
            views = [views[pos] for pos in chosen]
            views.sort(key=lambda item: (item["view"], item["dicom"]))

        images = torch.stack(
            [self.transform(read_image_pil(item["path"], self.size)) for item in views]
        )
        target = group["labels"]
        return (
            images,
            None if target is None else torch.as_tensor(target, dtype=torch.float32),
            tuple(item["view"] for item in views),
            group["subject"],
            group["study"],
        )


def collate_studies(batch):
    """将视图数不等的多个 Study 拼接为单批张量，并记录每张图所属 Study 索引。"""
    images, targets, signatures, subjects, studies, indices = [], [], [], [], [], []
    for pos, (views, target, sig, subj, sid) in enumerate(batch):
        images.append(views)
        if target is not None:
            targets.append(target)
        signatures.append(sig)
        subjects.append(subj)
        studies.append(sid)
        indices.extend([pos] * len(views))
    return (
        torch.cat(images, dim=0),
        None if not targets else torch.stack(targets, dim=0),
        torch.tensor(indices, dtype=torch.long),
        signatures,
        subjects,
        studies,
    )


class Heartbeat:
    """周期性进度日志，不虚构指标。"""

    def __init__(self, label, total, interval=20.0):
        self.label = label
        self.total = total
        self.interval = interval
        self.started = time.monotonic()
        self.last = 0.0

    def update(self, done, detail=""):
        now = time.monotonic()
        if now - self.last >= self.interval or done >= self.total:
            print(
                f"{self.label}: {done}/{self.total} ({now - self.started:.1f}s) {detail}",
                flush=True,
            )
            self.last = now
