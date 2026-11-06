"""默认从 D2 检查点续训 22 轮，以固定 D1+D2 独立 valid AUC 选模。"""

import copy
import json
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model import StudyDataset, collate_studies, create_model, pool_study_logits
from utils import (CONFIG_PATH, DATA_ROOT, GATES, MODEL_PATH, PRETRAIN_SHA256, ROOT,
                   Heartbeat, group_records, load_records)

EPOCHS = int(os.environ.get("CXR_NEW_EPOCHS", "22" if os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop" else "7"))
IMAGE_SIZE = 384
EMA_DECAY = 0.999
PROGRESS_DIR = ROOT / "项目文档" / "训练记录" / "submission" / "检查点"


def loss_name():
    default = "asl" if os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop" else "bce"
    name = os.environ.get("CXR_NEW_LOSS", default).lower()
    if name not in {"bce", "asl"}:
        raise ValueError("CXR_NEW_LOSS 只能是 bce 或 asl")
    return name


def initial_member():
    selected = os.environ.get("CXR_NEW_MEMBER", "D2").upper()
    direct_trial = (os.environ.get("CXR_NEW_STAGE", "develop").lower() == "develop"
                    and selected in {"D1", "D2"})
    name = os.environ.get("CXR_NEW_INIT_MEMBER", selected if direct_trial else "").upper()
    if name not in {"", "D1", "D2", "E1"}:
        raise ValueError("CXR_NEW_INIT_MEMBER 只能是 D1、D2 或 E1")
    return name or None


def selection_name():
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


def member_recipes():
    """复用参考报告第 18 轮 D1/D2/E1；三个成员分别从 ImageNet 初始化。"""
    return (dict(name="D1", seed=20261021, rho=0.05),
            dict(name="D2", seed=20261022, rho=0.05),
            dict(name="E1", seed=20261021, rho=0.10))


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
    suffix = "" if loss_name() == "bce" else "_asl"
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
                  scaler, best_auc, best_state, best_predictions, rng):
    """每轮原子保存训练与随机流；此文件不是可提交的最终模型。"""
    path = progress_path(stage, recipe["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format_version=1, stage=stage, recipe=recipe, epoch=epoch,
                   loss=loss_name(), initial_member=initial_member(),
                   selection_mode=selection_name(),
                   batch_size=batch_size, train_studies=len(groups), image_size=IMAGE_SIZE,
                   model=cpu_copy(model.state_dict()), ema=cpu_copy(ema.state_dict()),
                   optimizer=cpu_copy(optimizer.state_dict()), scaler=scaler.state_dict(),
                   best_auc=best_auc, best_state=best_state,
                   best_predictions=best_predictions, python_rng=random.getstate(),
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


def load_progress(stage, recipe, batch_size, groups, model, ema, optimizer, scaler, rng):
    """只加载本机生成的训练检查点；目标总轮数可以从 7 向后增加。"""
    path = progress_path(stage, recipe["name"])
    resume_default = "1" if stage == "develop" else "0"
    if os.environ.get("CXR_NEW_RESUME", resume_default) != "1":
        return 0, -1.0, None, None
    if not path.is_file() and os.environ.get("CXR_NEW_EXPERIMENT_TAG"):
        # 新实验第一次从既有检查点续训，后续只读自己的独立检查点。
        suffix = "" if loss_name() == "bce" else "_asl"
        if initial_member():
            suffix += f"_from_{initial_member()}"
        path = PROGRESS_DIR / f"{stage}_{recipe['name']}{suffix}.pth"
    if not path.is_file():
        return 0, -1.0, None, None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    validate_resume_metadata(saved, stage, recipe, batch_size, len(groups))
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
    progress = Heartbeat("独立 valid", len(loader.dataset))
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
        stage, recipe, batch_size, groups, model, ema, optimizer, scaler, rng)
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
    last_epoch_seconds = None
    if stop_after and start_epoch >= stop_after and start_epoch < EPOCHS:
        print("当前检查点已经达到本次时间盒轮次；未启动重复训练。", flush=True)
        return None, best_auc, best_predictions
    for epoch in range(start_epoch, EPOCHS):
        if deadline is not None and (datetime.now(deadline.tzinfo).timestamp()
                                     + (last_epoch_seconds or 0) + 3600 >= deadline.timestamp()):
            print("达到预设交付时间边界；已在完整轮次之间结束并保留可续训检查点。", flush=True)
            return None, best_auc, best_predictions
        epoch_started = time.monotonic()
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * schedule_factor(epoch)
        progress = Heartbeat(f'{recipe["name"]} epoch {epoch + 1}/{EPOCHS}', len(dataset))
        seen, loss_sum, steps = 0, 0.0, 0
        for images, targets, indices, signatures, _, _ in loader:
            images, targets = apply_mixup(images, targets, indices, signatures, 0.2, rng)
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
                      scaler, best_auc, best_state, best_predictions, rng)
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
    objective = loss_name()
    initial_member()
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
          f"batch={batch_size}，workers={workers}；检查点可续训。", flush=True)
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
        # 2 GiB 进程预算内，预留至少 512 MiB 给 CUDA 上下文等非分配器显存。
        fraction = min(requested_fraction, 1536 * 1024**2 / total_bytes)
        torch.cuda.set_per_process_memory_fraction(fraction)
        total_gb = total_bytes / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)}, 显存={total_gb:.1f}GiB，"
              f"启动空闲={free // 1024**2} MiB，PyTorch 分配上限={fraction:.0%}"
              f"（约 {total_bytes * fraction / 1024**2:.0f} MiB，另预留 512 MiB）", flush=True)
        if total_gb < 16 and batch_size >= 24:
            raise RuntimeError("参考 batch=24 需要约 24GiB GPU；本机显存不足。可设 CXR_NEW_BATCH_SIZE=2/4，"
                               "但这将不再是参考报告的精确批量配方。")
    else:
        if os.environ.get("CXR_ALLOW_CPU") != "1":
            raise RuntimeError("未检测到 CUDA GPU；为避免误在 CPU 上训练，请先选择可用的 GPU 解释器")
        print("显式允许 CPU 训练；EfficientNetV2-S + SAM 将非常慢。", flush=True)
    training = group_records(load_records(DATA_ROOT / "train.csv", DATA_ROOT / "train"))
    validation = group_records(load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid"))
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


if __name__ == "__main__":
    train()
