"""默认从 D2 检查点续训 22 轮，以固定 D1+D2 独立 valid AUC 选模。"""

import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model import (ConvNeXtCandidate, StudyDataset, collate_studies, create_model,
                   pool_study_logits)
from utils import (CONFIG_PATH, DATA_ROOT, GATES, MODEL_PATH, PRETRAIN_SHA256, ROOT,
                   Heartbeat, group_records, load_records)

EPOCHS = int(os.environ.get("CXR_NEW_EPOCHS", "22" if os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop" else "7"))
IMAGE_SIZE = 384
EMA_DECAY = 0.999
PROGRESS_DIR = ROOT / "项目文档" / "训练记录" / "submission" / "检查点"


def loss_name():
    default = "asl" if os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop" else "bce"
    name = os.environ.get("CXR_NEW_LOSS", default).lower()
    if name not in {"bce", "asl", "twoway"}:
        raise ValueError("CXR_NEW_LOSS 只能是 bce、asl 或 twoway")
    return name


def mixup_alpha():
    """可选 MixUp 强度；默认保持现有已评分训练配方。"""
    alpha = float(os.environ.get("CXR_NEW_MIXUP_ALPHA", "0.2"))
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("CXR_NEW_MIXUP_ALPHA 必须是 [0,1] 内的有限数字")
    return alpha


def initial_member():
    if os.environ.get("CXR_NEW_VALIDATION_MODE", "official") == "patient_fold":
        if os.environ.get("CXR_NEW_INIT_MEMBER"):
            raise ValueError("患者折交叉验证必须从公开 ImageNet 权重开始，不能热启动已看过训练集的模型")
        return None
    selected = os.environ.get("CXR_NEW_MEMBER", "D2").upper()
    direct_trial = (os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop"
                    and selected in {"D1", "D2"})
    name = os.environ.get("CXR_NEW_INIT_MEMBER", selected if direct_trial else "").upper()
    if name not in {"", "D1", "D2", "E1"}:
        raise ValueError("CXR_NEW_INIT_MEMBER 只能是 D1、D2 或 E1")
    return name or None


def selection_name():
    if os.environ.get("CXR_NEW_VALIDATION_MODE", "official") == "patient_fold":
        if os.environ.get("CXR_NEW_SELECTION", "member").lower() != "member":
            raise ValueError("患者折交叉验证只按该折单成员 AUC 保存；融合在折外预测齐备后评估")
        return "member"
    selected = os.environ.get("CXR_NEW_MEMBER", "D2").upper()
    developing = os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop"
    default = {"D2": "ensemble", "E1": "ensemble3"}.get(selected, "member") if developing else "member"
    name = os.environ.get("CXR_NEW_SELECTION", default).lower()
    if name not in {"member", "ensemble", "ensemble3"}:
        raise ValueError("CXR_NEW_SELECTION 只能是 member、ensemble 或 ensemble3")
    if (name == "ensemble" and (not developing or selected != "D2")):
        raise ValueError("固定 D1 融合 AUC 选模仅支持 D2 独立 valid 开发训练")
    if (name == "ensemble3" and (not developing or selected != "E1")):
        raise ValueError("固定 D1+D2 融合 AUC 选模仅支持 E1 独立 valid 开发训练")
    return name


def fixed_member_predictions(member, validation):
    """读取既有独立 valid 概率作为固定融合分支，绝不读取 test 标签。"""
    path = PROGRESS_DIR / ("develop_D1.pth" if member == "D1"
                           else "develop_D2_asl_from_D2.pth")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    predictions = np.asarray(saved.get("best_predictions"))
    if (saved.get("stage") != "develop" or saved.get("recipe", {}).get("name") != member
            or saved.get("image_size") != IMAGE_SIZE
            or predictions.shape != (len(validation), 10)
            or not np.isfinite(predictions).all()):
        raise ValueError(f"固定 {member} 检查点与当前独立 valid 不匹配")
    return predictions


def selection_auc(labels, candidate, fixed):
    if fixed is None:
        return macro_auc(labels, candidate)
    if len(fixed) == 1:
        return macro_auc(labels, 0.6 * fixed[0] + 0.4 * candidate)
    return macro_auc(labels, 0.54 * fixed[0] + 0.36 * fixed[1] + 0.10 * candidate)


class AsymmetricLoss(nn.Module):
    """ICCV 2021 ASL 候选；采用论文作者的负样本裁剪与非对称聚焦。"""

    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        probabilities = torch.sigmoid(logits.float())
        negatives = (1 - probabilities + self.clip).clamp(max=1)
        loss = (targets * torch.log(probabilities.clamp_min(self.eps))
                + (1 - targets) * torch.log(negatives.clamp_min(self.eps)))
        with torch.no_grad():
            correct = probabilities * targets + negatives * (1 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            focus = (1 - correct).clamp_min(0).pow(gamma)
        return -(loss * focus).mean()


class TwoWayLoss(nn.Module):
    """按 CVPR 2023 的类别/样本双向排序思想实现二值多标签实验损失。"""

    def __init__(self, positive_temperature=4.0, negative_temperature=1.0):
        super().__init__()
        self.positive_temperature = positive_temperature
        self.negative_temperature = negative_temperature

    def forward(self, logits, targets):
        values = logits.float()
        positive = targets > 0.5
        negative = ~positive
        terms = []
        for axis in (0, 1):
            usable = positive.any(dim=axis) & negative.any(dim=axis)
            if not usable.any():
                continue
            hard_positive = torch.logsumexp(
                (-values / self.positive_temperature).masked_fill(~positive, -1e4), dim=axis
            ) * self.positive_temperature
            hard_negative = torch.logsumexp(
                (values / self.negative_temperature).masked_fill(~negative, -1e4), dim=axis
            ) * self.negative_temperature
            terms.append(torch.nn.functional.softplus(
                hard_positive[usable] + hard_negative[usable]
            ).mean())
        if not terms:
            return torch.nn.functional.binary_cross_entropy_with_logits(values, targets.float())
        return sum(terms)


def member_recipes():
    """复用参考报告第 18 轮 D1/D2/E1；三个成员分别从 ImageNet 初始化。"""
    return (dict(name="D1", seed=20261021, rho=0.05),
            dict(name="D2", seed=20261022, rho=0.05),
            dict(name="E1", seed=20261021, rho=0.10))


def patient_group_folds(groups, count=3, seed=20261107):
    """官方 train 内固定患者折；一个患者的所有 Study 始终在同一折。"""
    if count < 2 or not groups:
        raise ValueError("患者折数量至少为 2，数据不能为空")
    by_subject = {}
    for group in groups:
        by_subject.setdefault(group["subject"], []).append(group)
    if len(by_subject) < count:
        raise ValueError("患者数量小于折数")
    rng = np.random.default_rng(seed)
    subjects = list(by_subject)
    rng.shuffle(subjects)
    subjects.sort(key=lambda subject: len(by_subject[subject]), reverse=True)
    bins = [[] for _ in range(count)]
    sizes = [0] * count
    for subject in subjects:
        minimum = min(sizes)
        options = [index for index, size in enumerate(sizes) if size == minimum]
        fold = int(rng.choice(options))
        bins[fold].extend(by_subject[subject])
        sizes[fold] += len(by_subject[subject])
    for fold in bins:
        targets = np.stack([group["labels"] for group in fold])
        if np.any(targets.sum(0) == 0) or np.any(targets.sum(0) == len(fold)):
            raise ValueError("患者折缺少某类阳性或阴性，请更换预设种子")
    return bins


def positive_weights(targets):
    """复用参考报告 sqrt((N-n+)/n+) 规则，上下限 1/4；只统计训练 Study。"""
    counts = targets.float().sum(0)
    total = len(targets)
    weights = ((total - counts) / counts.clamp_min(1)).sqrt().clamp(1, 4)
    return torch.where(counts > 0, weights, torch.full_like(weights, 4.0))


def schedule_factor(epoch):
    """复用参考报告 warmup 2、cosine 30 的前七轮，而非 cosine 7。"""
    if epoch < 2:
        return (epoch + 1) / 2
    # 30 轮后保持最低学习率，避免余弦曲线回升。
    return 0.01 + 0.99 * (1 + math.cos(math.pi * (min(epoch, 30) - 2) / 28)) / 2


def apply_mixup(images, labels, study_index, signatures, alpha, rng):
    """自编：仅配对视图数量与顺序相同的 Study，共享一个 Beta 系数。"""
    if alpha <= 0:
        return images, labels
    source_images, source_labels = images.clone(), labels.clone()
    mixed_images, mixed_labels = images.clone(), labels.clone()
    buckets = {}
    for position, signature in enumerate(signatures):
        # pin_memory=True 会把 DataLoader 批次中的 tuple 签名转成 list。
        buckets.setdefault(tuple(signature), []).append(position)
    for positions in buckets.values():
        positions = list(rng.permutation(positions))
        for left, right in zip(positions[::2], positions[1::2]):
            left_indices = (study_index == left).nonzero(as_tuple=True)[0]
            right_indices = (study_index == right).nonzero(as_tuple=True)[0]
            if len(left_indices) != len(right_indices):
                raise ValueError("同签名的 Study 视图数不一致")
            weight = float(rng.beta(alpha, alpha))
            mixed_images[left_indices] = weight * source_images[left_indices] + (1 - weight) * source_images[right_indices]
            mixed_images[right_indices] = weight * source_images[right_indices] + (1 - weight) * source_images[left_indices]
            mixed_labels[left] = weight * source_labels[left] + (1 - weight) * source_labels[right]
            mixed_labels[right] = weight * source_labels[right] + (1 - weight) * source_labels[left]
    return mixed_images, mixed_labels


def macro_auc(labels, probabilities):
    """自编：按并列值平均秩计算十类 Study macro AUROC；缺单侧类别不计入。"""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    scores = []
    for column in range(labels.shape[1]):
        y, p = labels[:, column], probabilities[:, column]
        positives, negatives = int(y.sum()), len(y) - int(y.sum())
        if not positives or not negatives:
            continue
        order = np.argsort(p, kind="stable")
        values = p[order]
        ranks = np.arange(1, len(y) + 1, dtype=np.float64)
        _, starts, counts = np.unique(values, return_index=True, return_counts=True)
        for start, count in zip(starts, counts):
            if count > 1:
                ranks[start:start + count] = (2 * start + count + 1) / 2
        positive_rank = ranks[y[order] > 0.5].sum()
        scores.append((positive_rank - positives * (positives + 1) / 2) / (positives * negatives))
    if not scores:
        raise ValueError("验证集所有类别均缺少阳性或阴性 Study")
    return float(np.mean(scores))


def set_seed(seed):
    """自编：每个成员重新建立随机流，不能从另一个成员续训。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def progress_path(stage, member):
    suffix = {"bce": "", "asl": "_asl", "twoway": "_twoway"}[loss_name()]
    if initial_member():
        suffix += f"_from_{initial_member()}"
    tag = os.environ.get("CXR_NEW_EXPERIMENT_TAG", "")
    if tag and (not tag.replace("_", "").isalnum() or len(tag) > 32):
        raise ValueError("CXR_NEW_EXPERIMENT_TAG 只能包含字母、数字和下划线，长度不超过32")
    return PROGRESS_DIR / f"{stage}_{member}{suffix}{'_' + tag if tag else ''}.pth"


def cpu_copy(value):
    """把中间训练状态写到 CPU，避免保存时额外占用共享显存。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def save_progress(stage, recipe, epoch, batch_size, groups, model, ema, optimizer,
                  scaler, best_auc, best_state, best_predictions, rng, validation=None):
    """每轮原子保存训练与随机流；此文件不是可提交的最终模型。"""
    path = progress_path(stage, recipe["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format_version=1, stage=stage, recipe=recipe, epoch=epoch,
                   loss=loss_name(), initial_member=initial_member(),
                   mixup_alpha=mixup_alpha(),
                   selection_mode=selection_name(),
                   batch_size=batch_size, train_studies=len(groups), image_size=IMAGE_SIZE,
                   model=cpu_copy(model.state_dict()), ema=cpu_copy(ema.state_dict()),
                   optimizer=cpu_copy(optimizer.state_dict()), scaler=scaler.state_dict(),
                   best_auc=best_auc, best_state=best_state,
                   best_predictions=best_predictions, python_rng=random.getstate(),
                   validation_mode=os.environ.get("CXR_NEW_VALIDATION_MODE", "official"),
                   valid_study_ids=([group["study"] for group in validation]
                                    if validation is not None else None),
                   numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                   mixup_rng=copy.deepcopy(rng.bit_generator.state))
    temporary = path.with_suffix(".pth.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    print(f"已保存可续训检查点：{path}，已完成 {epoch}/{EPOCHS} 轮", flush=True)


def validate_resume_metadata(saved, stage, recipe, batch_size, train_studies):
    """检查断点身份；显存受限时只允许显式减小批量继续训练。"""
    expected = (stage, recipe, train_studies, IMAGE_SIZE)
    actual = (saved.get("stage"), saved.get("recipe"),
              saved.get("train_studies"), saved.get("image_size"))
    if (saved.get("format_version") != 1 or actual != expected
            or saved["epoch"] > EPOCHS or saved.get("loss", "bce") != loss_name()
            or saved.get("mixup_alpha", 0.2) != mixup_alpha()
            or saved.get("initial_member") != initial_member()
            or saved.get("selection_mode", selection_name()) != selection_name()):
        raise ValueError("续训检查点与当前阶段、成员或数据不匹配")
    previous_batch = saved.get("batch_size")
    if previous_batch != batch_size:
        if (os.environ.get("CXR_NEW_ALLOW_BATCH_DECREASE") != "1"
                or not isinstance(previous_batch, int)
                or batch_size >= previous_batch):
            raise ValueError("续训批量变化需显式允许，且只可减小批量")
        print(f"显存受限：续训批量从 {previous_batch} 降至 {batch_size}；"
              "将增加每轮更新次数，记录为偏离参考配方。", flush=True)
    return previous_batch


def load_progress(stage, recipe, batch_size, groups, model, ema, optimizer, scaler, rng,
                  validation=None):
    """只加载本机生成的训练检查点；目标总轮数可以从 7 向后增加。"""
    path = progress_path(stage, recipe["name"])
    resume_default = "1" if stage == "develop" else "0"
    if os.environ.get("CXR_NEW_RESUME", resume_default) != "1":
        return 0, -1.0, None, None
    if (not path.is_file() and os.environ.get("CXR_NEW_EXPERIMENT_TAG")
            and not os.environ.get("CXR_NEW_SEED_OVERRIDE")
            and os.environ.get("CXR_NEW_VALIDATION_MODE", "official") != "patient_fold"):
        # 新实验第一次从既有检查点续训，后续只读自己的独立检查点。
        suffix = {"bce": "", "asl": "_asl", "twoway": "_twoway"}[loss_name()]
        if initial_member():
            suffix += f"_from_{initial_member()}"
        path = PROGRESS_DIR / f"{stage}_{recipe['name']}{suffix}.pth"
    if not path.is_file():
        return 0, -1.0, None, None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    validate_resume_metadata(saved, stage, recipe, batch_size, len(groups))
    if os.environ.get("CXR_NEW_VALIDATION_MODE", "official") == "patient_fold":
        expected_ids = [group["study"] for group in validation or []]
        if (saved.get("validation_mode") != "patient_fold"
                or saved.get("valid_study_ids") != expected_ids):
            raise ValueError("患者折断点对应的验证 Study 不一致，拒绝混用")
    model.load_state_dict(saved["model"], strict=True)
    ema.load_state_dict(saved["ema"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    rng.bit_generator.state = saved["mixup_rng"]
    print(f"从 {path} 续训，已完成 {saved['epoch']}/{EPOCHS} 轮", flush=True)
    return saved["epoch"], saved["best_auc"], saved["best_state"], saved["best_predictions"]


def make_optimizer(model):
    """复用参考报告 AdamW 分组学习率；norm 和 bias 不做权重衰减。"""
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        head = name.startswith("classifier.")
        decay = parameter.ndim >= 2 and not name.endswith(".bias")
        key = (head, decay)
        groups.setdefault(key, []).append(parameter)
    return torch.optim.AdamW([
        dict(params=params, lr=5e-4 if head else 1e-4,
             base_lr=5e-4 if head else 1e-4, weight_decay=1e-4 if decay else 0.0)
        for (head, decay), params in groups.items()])


def ema_update(ema, model):
    """自编：仅在 AdamW 成功更新后计算 EMA，BN 缓冲复制第一遍前向结果。"""
    with torch.no_grad():
        for old, new in zip(ema.parameters(), model.parameters()):
            old.lerp_(new, 1 - EMA_DECAY)
        for old, new in zip(ema.buffers(), model.buffers()):
            old.copy_(new)


def sam_batch(model, ema, optimizer, scaler, images, labels, indices, criterion, rho, device):
    """自编：SAM 两次前后向共用增强样本；第二次不污染第一遍 BN 缓冲。"""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        first = criterion(pool_study_logits(model(images), indices, len(labels)), labels)
    scaler.scale(first).backward()
    parameters = [item for item in model.parameters() if item.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([item.grad.detach().float().norm() for item in parameters]))
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        scaler.update(new_scale=scaler.get_scale() / 2)
        return float(first.detach()), False
    perturbations = []
    with torch.no_grad():
        for parameter in parameters:
            delta = parameter.grad * (rho / norm.clamp_min(1e-12))
            parameter.add_(delta)
            perturbations.append(delta)
    bn_snapshot = [(buffer, buffer.clone()) for name, buffer in model.named_buffers()
                   if "running_" in name or "num_batches_tracked" in name]
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            second = criterion(pool_study_logits(model(images), indices, len(labels)), labels)
        scaler.scale(second).backward()
    finally:
        with torch.no_grad():
            for parameter, delta in zip(parameters, perturbations):
                parameter.sub_(delta)
            for buffer, original in bn_snapshot:
                buffer.copy_(original)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= old_scale
    if updated:
        ema_update(ema, model)
    return float(second.detach()), updated


@torch.inference_mode()
def validate(model, loader, device):
    """自编：仅开发阶段在独立 valid 上计算 Study AUC；全量阶段禁止调用。"""
    model.eval()
    actual, predicted = [], []
    progress = Heartbeat("患者折 valid" if os.environ.get("CXR_NEW_VALIDATION_MODE") == "patient_fold"
                         else "独立 valid", len(loader.dataset))
    for images, targets, indices, _, _, _ in loader:
        logits = pool_study_logits(model(images.to(device)), indices.to(device), len(targets))
        actual.extend(targets.numpy())
        predicted.extend(torch.sigmoid(logits.float()).cpu().numpy())
        progress.update(len(actual))
    result = macro_auc(actual, predicted)
    return result, np.asarray(predicted)


def validate_weight_soup(ema, best_state, loader, device):
    """比较同一训练轨迹的两个 EMA 权重中点；不增加部署模型数量。"""
    current = {key: value.detach().cpu().clone() for key, value in ema.state_dict().items()}
    mixed = {}
    for key, value in current.items():
        older = best_state[key]
        mixed[key] = torch.lerp(older, value, 0.5) if value.is_floating_point() else value
    try:
        ema.load_state_dict(mixed, strict=True)
        auc, predictions = validate(ema, loader, device)
    finally:
        ema.load_state_dict(current, strict=True)
    return auc, predictions, mixed


def train_member(recipe, groups, validation, device, batch_size, workers, stage):
    """一个成员训练；开发期用独立 valid 选最佳，全量期按指定轮数保存。"""
    set_seed(recipe["seed"])
    mixup_strength = mixup_alpha()
    source = initial_member()
    model = create_model(pretrained=source is None).to(device)
    if source:
        if stage != "develop" or source != recipe["name"]:
            raise ValueError("部署模型热启动只用于同名成员的独立 valid 开发训练")
        if source == "E1":
            path = PROGRESS_DIR / "develop_E1.pth"
            previous = torch.load(path, map_location="cpu", weights_only=False)
            if (previous.get("stage") != "develop"
                    or previous.get("recipe", {}).get("name") != "E1"
                    or previous.get("image_size") != IMAGE_SIZE
                    or previous.get("train_studies") != len(groups)
                    or previous.get("best_state") is None):
                raise ValueError("现有 E1 独立验证检查点不适合作为训练初始权重")
            model.load_state_dict(previous["best_state"], strict=True)
            del previous
            print("从已有 E1 最佳 EMA 权重热启动独立候选；本次轮次重新计数。", flush=True)
        else:
            deployed = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            if (deployed.get("architecture") != "efficientnet_v2_s_study_pair"
                    or deployed.get("stage") != "develop_fixed"
                    or deployed.get("image_size") != IMAGE_SIZE
                    or source not in deployed.get("members", {})):
                raise ValueError("当前正式部署模型不适合作为训练初始权重")
            model.load_state_dict(deployed["members"][source], strict=True)
            del deployed
            print(f"从正式已评分模型的 {source} 成员热启动独立候选；不改动正式模型。", flush=True)
    ema = copy.deepcopy(model).eval()
    optimizer = make_optimizer(model)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    if loss_name() == "asl":
        criterion = AsymmetricLoss()
    elif loss_name() == "twoway":
        criterion = TwoWayLoss()
    else:
        weights = positive_weights(torch.as_tensor(np.stack([group["labels"] for group in groups]))).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    dataset = StudyDataset(groups, train=True, size=IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == "cuda", collate_fn=collate_studies)
    valid_loader = None
    if validation is not None:
        valid_loader = DataLoader(StudyDataset(validation, train=False, size=IMAGE_SIZE), batch_size=1,
                                  shuffle=False, num_workers=workers, collate_fn=collate_studies)
    best_auc, best_state, best_predictions = -1.0, None, None
    rng = np.random.default_rng(recipe["seed"] + 1010)
    start_epoch, best_auc, best_state, best_predictions = load_progress(
        stage, recipe, batch_size, groups, model, ema, optimizer, scaler, rng, validation)
    selection = selection_name()
    fixed_predictions = None
    if selection == "ensemble":
        fixed_predictions = (fixed_member_predictions("D1", validation),)
    elif selection == "ensemble3":
        fixed_predictions = (fixed_member_predictions("D1", validation),
                             fixed_member_predictions("D2", validation))
    valid_labels = np.stack([group["labels"] for group in validation]) if fixed_predictions is not None else None
    if fixed_predictions is not None and best_predictions is not None:
        # 旧版检查点以单成员 AUC 保存最佳；续训时改为同一 valid 上的融合 AUC。
        best_auc = selection_auc(valid_labels, best_predictions, fixed_predictions)
        print(f"当前续训最佳 {selection} 融合 AUC={best_auc:.8f}", flush=True)
    stop_after = int(os.environ.get("CXR_NEW_STOP_AFTER_EPOCH", "0"))
    deadline_text = os.environ.get("CXR_NEW_DEADLINE", "")
    deadline = datetime.fromisoformat(deadline_text) if deadline_text else None
    if deadline is not None and deadline.tzinfo is None:
        raise ValueError("CXR_NEW_DEADLINE 必须包含时区，例如 +08:00")
    train_until_deadline = os.environ.get("CXR_NEW_TRAIN_UNTIL_DEADLINE", "0") == "1"
    last_epoch_seconds = None
    if stop_after and start_epoch >= stop_after and start_epoch < EPOCHS:
        print("当前检查点已经达到本次时间盒轮次；未启动重复训练。", flush=True)
        return None, best_auc, best_predictions
    for epoch in range(start_epoch, EPOCHS):
        lead_seconds = 0 if train_until_deadline else (last_epoch_seconds or 0) + 3600
        if deadline is not None and (datetime.now(deadline.tzinfo).timestamp()
                                     + lead_seconds >= deadline.timestamp()):
            print("达到预设交付时间边界；已在完整轮次之间结束并保留可续训检查点。", flush=True)
            return None, best_auc, best_predictions
        epoch_started = time.monotonic()
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * schedule_factor(epoch)
        progress = Heartbeat(f'{recipe["name"]} epoch {epoch + 1}/{EPOCHS}', len(dataset))
        seen, loss_sum, steps = 0, 0.0, 0
        for images, targets, indices, signatures, _, _ in loader:
            images, targets = apply_mixup(images, targets, indices, signatures, mixup_strength, rng)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            indices = indices.to(device, non_blocking=True)
            loss, updated = sam_batch(model, ema, optimizer, scaler, images, targets, indices,
                                      criterion, recipe["rho"], device)
            seen += len(targets)
            loss_sum += loss * len(targets)
            steps += int(updated)
            progress.update(seen, f"loss={loss_sum/seen:.5f}, 成功更新={steps}")
        message = f'{recipe["name"]} epoch {epoch + 1}/{EPOCHS}: loss={loss_sum/seen:.6f}, 成功更新={steps}'
        if valid_loader is not None:
            auc, probabilities = validate(ema, valid_loader, device)
            selected_auc = (selection_auc(valid_labels, probabilities, fixed_predictions)
                            if fixed_predictions is not None else auc)
            previous_best = best_auc
            improved = selected_auc > previous_best
            if improved:
                best_auc = selected_auc
                best_state = {key: value.detach().cpu().clone() for key, value in ema.state_dict().items()}
                best_predictions = probabilities
            if os.environ.get("CXR_NEW_WEIGHT_SOUP") == "1" and best_state is not None and previous_best >= 0:
                soup_auc, soup_probs, soup_state = validate_weight_soup(ema, best_state, valid_loader, device)
                soup_selected = (selection_auc(valid_labels, soup_probs, fixed_predictions)
                                 if fixed_predictions is not None else soup_auc)
                if soup_selected > best_auc:
                    best_auc, best_state, best_predictions = soup_selected, soup_state, soup_probs
                    message += f", 权重平均提升至={soup_selected:.8f}"
            message += (f", valid 单成员 AUROC={auc:.8f}, 选模 AUROC={selected_auc:.8f}, "
                        f"此前最佳={previous_best:.8f}, {'更新' if improved else '保留'}")
        print(message, flush=True)
        save_progress(stage, recipe, epoch + 1, batch_size, groups, model, ema, optimizer,
                      scaler, best_auc, best_state, best_predictions, rng, validation)
        last_epoch_seconds = time.monotonic() - epoch_started
        if stop_after and epoch + 1 >= stop_after and epoch + 1 < EPOCHS:
            print("达到本次时间盒轮次；保留检查点，正式三成员模型尚未完成。", flush=True)
            return None, best_auc, best_predictions
    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in ema.state_dict().items()}
    del model, ema, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, best_auc, best_predictions


def train():
    """自编：最终阶段固定配方并入官方 valid；只有开发阶段使用独立验证。"""
    stage = os.environ.get("CXR_NEW_STAGE", "develop").lower()
    if stage not in {"develop", "final"}:
        raise ValueError("CXR_NEW_STAGE 只能是 develop 或 final")
    validation_mode = os.environ.get("CXR_NEW_VALIDATION_MODE", "official")
    if validation_mode not in {"official", "patient_fold"} or (stage == "final" and validation_mode != "official"):
        raise ValueError("验证模式只能是 official 或开发期 patient_fold")
    objective = loss_name()
    initial_member()
    mixup_strength = mixup_alpha()
    if objective == "twoway" and mixup_strength != 0:
        raise ValueError("Two-Way Loss 需要二值标签；本次实验请设置 CXR_NEW_MIXUP_ALPHA=0")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("CXR_NEW_BATCH_SIZE", "2"))
    workers = int(os.environ.get("CXR_NUM_WORKERS", "2"))
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size 至少 1，num_workers 不能为负")
    if EPOCHS < 1:
        raise ValueError("CXR_NEW_EPOCHS 至少为 1")
    selected = os.environ.get("CXR_NEW_MEMBER", "D2" if stage == "develop" else "all").upper()
    if selected not in {"ALL", "D1", "D2", "E1"}:
        raise ValueError("CXR_NEW_MEMBER 只能是 all、D1、D2 或 E1")
    if initial_member() and (stage != "develop" or initial_member() != selected):
        raise ValueError("热启动成员必须与开发阶段训练成员相同")
    print(f"本次训练：{stage}，成员={selected}，损失={objective}，"
          f"初始权重={initial_member() or 'ImageNet'}，轮次={EPOCHS}，"
          f"batch={batch_size}，workers={workers}，MixUp alpha={mixup_strength:g}；检查点可续训。", flush=True)
    torch.set_num_threads(int(os.environ.get("CXR_NUM_THREADS", "4")))
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        minimum = int(os.environ.get("CXR_MIN_FREE_GPU_MB", "5000"))
        if minimum < 0 or free < minimum * 1024**2:
            raise RuntimeError(f"空闲显存 {free // 1024**2} MiB，不满足 {minimum} MiB 门槛")
        requested_fraction = float(os.environ.get("CXR_GPU_MEMORY_FRACTION", "0.18"))
        if not 0 < requested_fraction <= 1:
            raise ValueError("CXR_GPU_MEMORY_FRACTION 必须在 (0,1] 内")
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        # 默认仍保留旧的 2 GiB 预算；仅显式设置时可用空闲 GPU 加速患者折实验。
        cap_mb = int(os.environ.get("CXR_NEW_MEMORY_CAP_MB", "1536"))
        if cap_mb < 256 or cap_mb > total_bytes // 1024**2:
            raise ValueError("CXR_NEW_MEMORY_CAP_MB 超出当前 GPU 范围")
        fraction = min(requested_fraction, cap_mb * 1024**2 / total_bytes)
        torch.cuda.set_per_process_memory_fraction(fraction)
        total_gb = total_bytes / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)}, 显存={total_gb:.1f}GiB，"
              f"启动空闲={free // 1024**2} MiB，PyTorch 分配上限={fraction:.0%}"
              f"（约 {total_bytes * fraction / 1024**2:.0f} MiB，另预留 CUDA 上下文开销）", flush=True)
        if total_gb < 16 and batch_size >= 24:
            raise RuntimeError("参考 batch=24 需要约 24GiB GPU；本机显存不足。可设 CXR_NEW_BATCH_SIZE=2/4，"
                               "但这将不再是参考报告的精确批量配方。")
    else:
        if os.environ.get("CXR_ALLOW_CPU") != "1":
            raise RuntimeError("未检测到 CUDA GPU；为避免误在 CPU 上训练，请先选择可用的 GPU 解释器")
        print("显式允许 CPU 训练；EfficientNetV2-S + SAM 将非常慢。", flush=True)
    training = group_records(load_records(DATA_ROOT / "train.csv", DATA_ROOT / "train"))
    validation = (group_records(load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid"))
                  if validation_mode == "official" else None)
    if validation_mode == "patient_fold":
        fold_number = int(os.environ.get("CXR_CV_FOLD", "-1"))
        fold_count = int(os.environ.get("CXR_CV_FOLDS", "3"))
        fold_seed = int(os.environ.get("CXR_CV_SEED", "20261107"))
        tag = os.environ.get("CXR_NEW_EXPERIMENT_TAG", "")
        if (not 0 <= fold_number < fold_count or fold_count < 2
                or not tag or not tag.startswith(f"cv{fold_count}f{fold_number}_")):
            raise ValueError("患者折需要 CXR_CV_FOLD、CXR_CV_FOLDS 及 cv<折数>f<编号>_ 开头的独立实验标记")
        folds = patient_group_folds(training, fold_count, fold_seed)
        validation = folds[fold_number]
        training = [group for index, fold in enumerate(folds) if index != fold_number
                    for group in fold]
        if {g["subject"] for g in training} & {g["subject"] for g in validation}:
            raise ValueError("患者折训练与验证存在患者重叠")
        print(f"患者折 {fold_number + 1}/{fold_count}：训练={len(training)} Study，"
              f"折外验证={len(validation)} Study，种子={fold_seed}；官方 valid 未参与本次选模。", flush=True)
    if stage == "final":
        overlap = {group["study"] for group in training} & {group["study"] for group in validation}
        if overlap:
            raise ValueError("官方 train 与 valid 有重复 Study，禁止直接合并")
        groups, check = training + validation, None
        print(f"最终全量训练: {len(groups)} Study；valid 已并入训练，不再报告独立验证 AUC。", flush=True)
    else:
        groups, check = training, validation
        print(f"开发检查: train={len(groups)} Study，独立 valid={len(check)} Study。", flush=True)
    states, predictions = {}, []
    recipes = [item for item in member_recipes()
               if selected == "ALL" or item["name"] == selected]
    seed_override = os.environ.get("CXR_NEW_SEED_OVERRIDE")
    if seed_override is not None:
        if (stage != "develop" or validation_mode != "official"
                or selected == "ALL" or initial_member()
                or not os.environ.get("CXR_NEW_EXPERIMENT_TAG")):
            raise ValueError("新随机种子仅用于独立标记的单成员 ImageNet 开发候选")
        seed_value = int(seed_override)
        if not 0 <= seed_value < 2**32:
            raise ValueError("CXR_NEW_SEED_OVERRIDE 超出随机种子范围")
        recipes = [dict(item, seed=seed_value) for item in recipes]
    for recipe in recipes:
        print(f'开始 {recipe["name"]}: loss={objective}, init={initial_member() or "ImageNet"}, '
              f'seed={recipe["seed"]}, SAM rho={recipe["rho"]}, '
              f'batch={batch_size}, 轮次={EPOCHS}', flush=True)
        state, best_auc, probabilities = train_member(
            recipe, groups, check, device, batch_size, workers, stage)
        if state is None:
            return
        states[recipe["name"]] = state
        if probabilities is not None:
            predictions.append(probabilities)
            print(f'{recipe["name"]} 自身最佳 valid AUROC={best_auc:.8f}', flush=True)
    if stage == "develop":
        from model import mean_member_probabilities
        fused = mean_member_probabilities([torch.from_numpy(item) for item in predictions]).numpy()
        labels = np.stack([group["labels"] for group in validation])
        scope = "单成员" if len(predictions) == 1 else f"{len(predictions)}成员融合"
        print(f"开发期{scope} valid Study macro AUROC={macro_auc(labels, fused):.8f}；"
              "未写最终模型/CSV。", flush=True)
        return
    if selected != "ALL":
        print("仅完成单成员训练；保留检查点，不写三成员正式模型。", flush=True)
        return
    checkpoint = dict(architecture="efficientnet_v2_s_study_triple", stage="final",
                      loss=objective, initial_member=initial_member(),
                      image_size=IMAGE_SIZE, epochs=EPOCHS, members=states, gates=list(GATES),
                      pretrained_sha256=PRETRAIN_SHA256,
                      train_studies=len(groups), created_at=datetime.now().isoformat())
    # 全量训练没有独立 valid；新模型先写候选目录，不覆盖已获官网 77.71 的双成员部署。
    candidate_dir = PROGRESS_DIR.parent / "候选最终模型"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_model = candidate_dir / "model.pt"
    temporary = candidate_dir / "model.pt.tmp"
    torch.save(checkpoint, temporary)
    os.replace(temporary, candidate_model)
    candidate_config = candidate_dir / "config.json"
    config_temp = candidate_dir / "config.json.tmp"
    config_temp.write_text(json.dumps({key: value for key, value in checkpoint.items() if key != "members"},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(config_temp, candidate_config)
    print(f"三成员全量候选已保存: {candidate_model}；现有 77.71 分模型/CSV 未覆盖。", flush=True)


def train_convnext_candidate():
    """在现有 Study 级训练流程上续训异构分支，只保存独立候选。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("ConvNeXt 候选训练需要 CUDA")
    torch.set_num_threads(int(os.environ.get("CXR_NUM_THREADS", "8")))
    workers = int(os.environ.get("CXR_NUM_WORKERS", "4"))
    batch_size = int(os.environ.get("CXR_CONVNEXT_BATCH_SIZE", "4"))
    epochs = int(os.environ.get("CXR_CONVNEXT_EPOCHS", "1"))
    minimum = int(os.environ.get("CXR_MIN_FREE_GPU_MB", "6500"))
    fraction = float(os.environ.get("CXR_GPU_MEMORY_FRACTION", "0.85"))
    free, _ = torch.cuda.mem_get_info()
    if (workers < 0 or batch_size < 1 or epochs < 1 or minimum < 0
            or not 0 < fraction <= 1 or free < minimum * 1024**2):
        raise ValueError("ConvNeXt 参数无效或启动空闲显存不足")
    torch.cuda.set_per_process_memory_fraction(fraction)
    print(f"ConvNeXt 候选：空闲显存={free // 1024**2} MiB，"
          f"batch={batch_size} Study，workers={workers}，轮次={epochs}；正式提交保持原样。", flush=True)

    mode = os.environ.get("CXR_NEW_VALIDATION_MODE", "official")
    if mode not in {"official", "patient_fold"}:
        raise ValueError("ConvNeXt 验证模式无效")
    training = group_records(load_records(DATA_ROOT / "train.csv", DATA_ROOT / "train"))
    if mode == "patient_fold":
        fold_number = int(os.environ.get("CXR_CV_FOLD", "-1"))
        fold_count = int(os.environ.get("CXR_CV_FOLDS", "3"))
        fold_seed = int(os.environ.get("CXR_CV_SEED", "20261107"))
        if not 0 <= fold_number < fold_count or fold_count < 2:
            raise ValueError("患者折编号或折数无效")
        folds = patient_group_folds(training, fold_count, fold_seed)
        validation = folds[fold_number]
        training = [group for index, fold in enumerate(folds) if index != fold_number
                    for group in fold]
        print(f"ConvNeXt 患者折 {fold_number + 1}/{fold_count}：训练={len(training)}，"
              f"折外验证={len(validation)}；官方 valid 不参与。", flush=True)
    else:
        validation = group_records(load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid"))
    labels = np.stack([group["labels"] for group in validation])
    baseline = None
    baseline_auc = -1.
    if mode == "official":
        fixed = [fixed_member_predictions(name, validation) for name in ("D1", "D2")]
        e1_checkpoint = torch.load(PROGRESS_DIR / "develop_E1_asl_from_E1.pth",
                                   map_location="cpu", weights_only=False)
        e1 = np.asarray(e1_checkpoint.get("best_predictions"))
        if (e1.shape != labels.shape or not np.isfinite(e1).all()):
            raise ValueError("固定 E1 验证概率与当前验证集不匹配")
        baseline = .54 * fixed[0] + .36 * fixed[1] + .10 * e1
        baseline_auc = macro_auc(labels, baseline)
        if abs(baseline_auc - .8146433421951411) > 1e-9:
            raise ValueError("正式 77.92 分模型与独立 valid 基线不一致")

    candidate_dir = PROGRESS_DIR.parent / "异构融合候选"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    initialization = os.environ.get("CXR_CONVNEXT_INIT", "archive").lower()
    experiment_tag = os.environ.get("CXR_CONVNEXT_EXPERIMENT_TAG", "")
    if initialization not in {"archive", "imagenet"}:
        raise ValueError("CXR_CONVNEXT_INIT 只能为 archive 或 imagenet")
    if experiment_tag and (len(experiment_tag) > 32 or not experiment_tag.replace("_", "").isalnum()):
        raise ValueError("ConvNeXt 实验标记只能包含字母、数字和下划线，长度不超过32")
    if mode == "official" and initialization == "imagenet" and not experiment_tag:
        raise ValueError("全量 ImageNet 实验必须提供独立的 CXR_CONVNEXT_EXPERIMENT_TAG")
    if mode == "patient_fold" and experiment_tag:
        raise ValueError("患者折已有独立检查点路径，不需要额外实验标记")
    suffix = (f"_{experiment_tag}" if mode == "official" and experiment_tag
              else "" if mode == "official"
              else f"_cv{fold_count}f{fold_number}_s{fold_seed}")
    progress_path = candidate_dir / f"convnext_study_candidate{suffix}.pth"
    source_path = ROOT / "项目文档/训练记录/submission2/续训候选/candidate_convnext_tiny.pth"
    model = ConvNeXtCandidate().to(device)
    fresh_public = (mode == "patient_fold" or initialization == "imagenet") and not progress_path.is_file()
    if fresh_public:
        public_path = os.environ.get("CXR_CONVNEXT_PRETRAIN", str(candidate_dir / "convnext_tiny-983f1562.pth"))
        if not os.path.isfile(public_path):
            os.makedirs(os.path.dirname(os.path.abspath(public_path)), exist_ok=True)
            temporary_public = public_path + ".download"
            try:
                urlretrieve("https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
                            temporary_public)
                with open(temporary_public, "rb") as stream:
                    downloaded = hashlib.file_digest(stream, "sha256").hexdigest()
                if downloaded != "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d":
                    raise ValueError("下载的公开 ConvNeXt 权重 SHA-256 不符")
                os.replace(temporary_public, public_path)
            finally:
                if os.path.exists(temporary_public):
                    os.unlink(temporary_public)
        with open(public_path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d":
            raise ValueError("公开 ConvNeXt 权重 SHA-256 不符")
        public = torch.load(public_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.backbone.load_state_dict(
            {key: value for key, value in public.items() if not key.startswith("classifier.2.")},
            strict=False)
        if (set(missing) != {"classifier.2.1.weight", "classifier.2.1.bias"}
                or unexpected):
            raise ValueError("公开 ConvNeXt 权重与当前分类头不匹配")
        source = {}
        print("从已核验的公开 ImageNet ConvNeXt 权重初始化；不读取旧候选。", flush=True)
    else:
        source = torch.load(progress_path if progress_path.is_file() else source_path,
                            map_location="cpu", weights_only=False)
        state = source.get("latest_state", source.get("state_dict"))
        if source.get("architecture") not in {"convnext_tiny", "convnext_study"} or state is None:
            raise ValueError("ConvNeXt 来源检查点结构不匹配")
        if mode == "patient_fold" and (
                source.get("validation_mode") != mode
                or source.get("fold_number") != fold_number
                or source.get("fold_seed") != fold_seed
                or source.get("valid_study_ids") != [group["study"] for group in validation]):
            raise ValueError("患者折断点身份不匹配，拒绝混用")
        if mode == "official" and experiment_tag and (
                source.get("validation_mode") != mode
                or source.get("experiment_tag") != experiment_tag
                or source.get("initialization") != initialization
                or source.get("valid_study_ids") != [group["study"] for group in validation]):
            raise ValueError("全量实验断点身份不匹配，拒绝混用")
        model.load_state_dict(state, strict=True)
    ema = copy.deepcopy(model).eval()
    if "ema_state" in source:
        ema.load_state_dict(source["ema_state"], strict=True)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.features.parameters(), "lr": 1e-5 if fresh_public else 1e-6},
        {"params": model.backbone.classifier.parameters(), "lr": 3e-4 if fresh_public else 3e-5},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    criterion = AsymmetricLoss()
    start_epoch = int(source.get("completed_epochs", 0))
    if "optimizer" in source:
        optimizer.load_state_dict(source["optimizer"])
        scaler.load_state_dict(source["scaler"])
    train_loader = DataLoader(StudyDataset(training, train=True, size=IMAGE_SIZE),
                              batch_size=batch_size, shuffle=True, num_workers=workers,
                              pin_memory=True, collate_fn=collate_studies)
    valid_loader = DataLoader(StudyDataset(validation, train=False, size=IMAGE_SIZE),
                              batch_size=1, shuffle=False, num_workers=workers,
                              pin_memory=True, collate_fn=collate_studies)
    best_auc = float(source.get("best_fused_auc", baseline_auc))
    best_state = source.get("best_state")
    best_predictions = source.get("best_predictions")
    _, initial_predictions = validate(ema, valid_loader, device)
    initial_auc = macro_auc(labels, initial_predictions if baseline is None
                            else .8 * baseline + .2 * initial_predictions)
    if initial_auc > best_auc:
        best_auc = initial_auc
        best_state = cpu_copy(ema.state_dict())
        best_predictions = initial_predictions
    print(f"{'折外单分支' if baseline is None else '正式基线+20%融合'}："
          f"基线={baseline_auc:.8f}；初始={initial_auc:.8f}。", flush=True)

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        total_loss, seen = 0., 0
        progress = Heartbeat(f"ConvNeXt Study epoch {epoch + 1}", len(training))
        for images, targets, indices, _, _, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            indices = indices.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits = pool_study_logits(model(images), indices, len(targets))
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("ConvNeXt 候选训练损失非有限")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                ema_update(ema, model)
            total_loss += float(loss.detach()) * len(targets)
            seen += len(targets)
            progress.update(seen, f"loss={total_loss / seen:.5f}")
        single_auc, predictions = validate(ema, valid_loader, device)
        fusion_auc = macro_auc(labels, predictions if baseline is None
                               else .8 * baseline + .2 * predictions)
        if fusion_auc > best_auc:
            best_auc = fusion_auc
            best_state = cpu_copy(ema.state_dict())
            best_predictions = predictions
        payload = dict(architecture="convnext_study", completed_epochs=epoch + 1,
                       latest_state=cpu_copy(model.state_dict()),
                       ema_state=cpu_copy(ema.state_dict()),
                       best_state=best_state, best_fused_auc=best_auc,
                       best_predictions=best_predictions,
                       valid_study_ids=[group["study"] for group in validation],
                       validation_mode=mode,
                       initialization=initialization,
                       experiment_tag=experiment_tag,
                       fold_number=fold_number if mode == "patient_fold" else None,
                       fold_seed=fold_seed if mode == "patient_fold" else None,
                       optimizer=cpu_copy(optimizer.state_dict()), scaler=scaler.state_dict(),
                       baseline_auc=baseline_auc, fixed_convnext_weight=.2,
                       train_studies=len(training), valid_studies=len(validation),
                       image_size=IMAGE_SIZE)
        temporary = progress_path.with_suffix(".pth.tmp")
        torch.save(payload, temporary)
        os.replace(temporary, progress_path)
        print(f"ConvNeXt epoch {epoch + 1}: loss={total_loss / seen:.6f}，"
              f"单分支 AUC={single_auc:.8f}，选模 AUC={fusion_auc:.8f}，"
              f"历史最佳={best_auc:.8f}；候选={progress_path}", flush=True)
    print("候选训练结束；正式模型和 CSV 未修改。", flush=True)


def compare_patient_fold_fusion():
    """仅比较同折外预测；任一模型见过该患者则拒绝比较。"""
    count = int(os.environ.get("CXR_CV_FOLDS", "3"))
    seed = int(os.environ.get("CXR_CV_SEED", "20261107"))
    if count != 3:
        raise ValueError("当前异构融合实验预设为三个患者折")
    groups = group_records(load_records(DATA_ROOT / "train.csv", DATA_ROOT / "train"))
    folds = patient_group_folds(groups, count, seed)
    predictions = {}
    fold_scores = []
    candidate_dir = PROGRESS_DIR.parent / "异构融合候选"
    for index, fold in enumerate(folds):
        ids = [group["study"] for group in fold]
        conv_path = candidate_dir / f"convnext_study_candidate_cv{count}f{index}_s{seed}.pth"
        v2_path = PROGRESS_DIR / f"develop_D1_asl_cv{count}f{index}_D1.pth"
        conv = torch.load(conv_path, map_location="cpu", weights_only=False)
        v2 = torch.load(v2_path, map_location="cpu", weights_only=False)
        if (conv.get("validation_mode") != "patient_fold"
                or v2.get("validation_mode") != "patient_fold"
                or conv.get("valid_study_ids") != ids
                or v2.get("valid_study_ids") != ids
                or conv.get("train_studies") != len(groups) - len(fold)
                or v2.get("train_studies") != len(groups) - len(fold)):
            raise ValueError(f"第 {index} 折检查点的数据身份不一致")
        conv_p = np.asarray(conv.get("best_predictions"))
        v2_p = np.asarray(v2.get("best_predictions"))
        labels = np.stack([group["labels"] for group in fold])
        if (conv_p.shape != labels.shape or v2_p.shape != labels.shape
                or not np.isfinite(conv_p).all() or not np.isfinite(v2_p).all()):
            raise ValueError(f"第 {index} 折预测不完整")
        for study, target, first, second in zip(ids, labels, v2_p, conv_p):
            if study in predictions:
                raise ValueError("Study 在多个折中重复")
            predictions[study] = (target, first, second)
        fold_scores.append((macro_auc(labels, v2_p),
                            macro_auc(labels, .8 * v2_p + .2 * conv_p)))
    expected = [group["study"] for group in groups]
    if set(predictions) != set(expected) or len(predictions) != len(expected):
        raise ValueError("折外预测未覆盖官方 train 的全部 Study")
    labels = np.stack([predictions[study][0] for study in expected])
    v2 = np.stack([predictions[study][1] for study in expected])
    conv = np.stack([predictions[study][2] for study in expected])
    print(f"患者折外 {len(expected)} Study：V2-S={macro_auc(labels, v2):.8f}，"
          f"ConvNeXt={macro_auc(labels, conv):.8f}，"
          f"预设 80/20 融合={macro_auc(labels, .8 * v2 + .2 * conv):.8f}；"
          f"逐折 V2-S/融合={fold_scores}。", flush=True)
    print("这是官方 train 内的折外架构对照；不能当作正式 77.92 模型的独立验证分数。", flush=True)


if __name__ == "__main__":
    action = os.environ.get("CXR_NEW_ACTION", "").lower()
    if action == "convnext_candidate":
        train_convnext_candidate()
    elif action == "cv_compare":
        compare_patient_fold_fusion()
    else:
        train()
