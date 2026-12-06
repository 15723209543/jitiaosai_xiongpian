"""国赛训练引擎：支持 SAM + 精确梯度累积、AMP AdamW、EMA、Study MixUp、断点续训与双格式日志。"""

import copy
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from utils.data import Heartbeat, StudyDataset, collate_studies
from train.losses import build_criterion
from utils.metrics import evaluate_finals_metrics, search_best_gate
from model import BACKBONE_SPECS, create_model, load_state_flexible, pool_study_logits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cpu_copy(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_copy(v) for v in obj)
    return copy.deepcopy(obj)


def make_optimizer(model, head_lr, backbone_lr, weight_decay):
    groups = {}
    head_markers = (
        "gap_fc", "att_convs", "att_scale", "cross_attn", "self_attn",
        "queries", "cls_w", "cls_b", "q_norm", "kv_norm", "sa_norm",
        "ffn_norm", ".cpe.", ".proj.", ".ffn.", "mv_",
    )
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = (
            name.startswith("classifier.")
            or name.startswith("head.")
            or ".classifier." in name
            or ".head." in name
            or any(tok in name for tok in head_markers)
        )
        decay = (
            param.ndim >= 2
            and not name.endswith(".bias")
            and "att_scale" not in name
            and "queries" not in name
            and "cls_w" not in name
            and "norm" not in name
        )
        groups.setdefault((is_head, decay), []).append(param)
    return torch.optim.AdamW([
        {
            "params": params,
            "lr": head_lr if is_head else backbone_lr,
            "base_lr": head_lr if is_head else backbone_lr,
            "weight_decay": weight_decay if decay else 0.0,
        }
        for (is_head, decay), params in groups.items()
    ])


def lr_schedule_factor(epoch, total_epochs, warmup_epochs=2, min_ratio=0.01):
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    span = max(total_epochs - warmup_epochs, 1)
    progress = min(max(epoch - warmup_epochs, 0), span) / float(span)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def ema_update(ema, model, decay):
    with torch.no_grad():
        for old, new in zip(ema.parameters(), model.parameters()):
            old.lerp_(new, 1.0 - decay)
        for old, new in zip(ema.buffers(), model.buffers()):
            old.copy_(new)


def apply_study_mixup(images, labels, study_index, signatures, alpha, rng):
    """仅配对视图签名一致的 Study 做 MixUp，保证 Study 级多视图语义对齐。"""
    if alpha <= 0:
        return images, labels
    src_img, src_lbl = images.clone(), labels.clone()
    out_img, out_lbl = images.clone(), labels.clone()
    buckets = {}
    for pos, sig in enumerate(signatures):
        buckets.setdefault(tuple(sig), []).append(pos)
    for positions in buckets.values():
        perm = list(rng.permutation(positions))
        for left, right in zip(perm[::2], perm[1::2]):
            l_idx = (study_index == left).nonzero(as_tuple=True)[0]
            r_idx = (study_index == right).nonzero(as_tuple=True)[0]
            if len(l_idx) != len(r_idx):
                continue
            lam = float(rng.beta(alpha, alpha))
            out_img[l_idx] = lam * src_img[l_idx] + (1.0 - lam) * src_img[r_idx]
            out_img[r_idx] = lam * src_img[r_idx] + (1.0 - lam) * src_img[l_idx]
            out_lbl[left] = lam * src_lbl[left] + (1.0 - lam) * src_lbl[right]
            out_lbl[right] = lam * src_lbl[right] + (1.0 - lam) * src_lbl[left]
    return out_img, out_lbl


def _step_macro_batch(model, ema, optimizer, scaler, micro_batches, criterion,
                      sam_rho, ema_decay, device, use_cl=False, kd_weight=0.0, kd_temp=2.0,
                      label_smoothing=0.0):
    """执行一个宏观优化步（支持 grad_accum >= 1、Logit 蒸馏、非对称广义标签平滑与 SAM / 普通 AMP AdamW）。"""
    use_amp = device.type == "cuda"
    n_micro = len(micro_batches)
    optimizer.zero_grad(set_to_none=True)

    def _smooth_targets(y):
        if label_smoothing <= 0.0:
            return y
        # IEEE TMI 2024/2025 长尾噪声胸片非对称广义平滑：缓解 NLP 伪阳/漏标过拟合，同时避免淹没 1% 罕见类先验
        return y * (1.0 - label_smoothing) + (0.15 * label_smoothing) * (1.0 - y)

    def _compute_loss(imgs_cpu, lbls_cpu, idxs_cpu):
        imgs = imgs_cpu.to(device, non_blocking=True, memory_format=torch.channels_last) if use_cl else imgs_cpu.to(device, non_blocking=True)
        lbls = lbls_cpu.to(device, non_blocking=True)
        idxs = idxs_cpu.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            raw_out = model(imgs, study_index=idxs) if getattr(model, "head_type", "") == "mv_mldecoder" else model(imgs)
            st_logits = pool_study_logits(raw_out, idxs, len(lbls))
        if kd_weight > 0 and lbls.shape[1] >= 20:
            hard_y = _smooth_targets(lbls[:, :10])
            t_logits = lbls[:, 10:20]
            sup_loss = criterion(st_logits, hard_y)
            t_probs = torch.sigmoid(t_logits[:, :9].float() / kd_temp)
            kd_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                st_logits[:, :9].float() / kd_temp, t_probs
            ) * (kd_temp * kd_temp)
            return (1.0 - kd_weight) * sup_loss + kd_weight * kd_loss, len(lbls)
        return criterion(st_logits, _smooth_targets(lbls)), len(lbls)

    if sam_rho <= 0:
        loss_total, n_studies = 0.0, 0
        for imgs_cpu, lbls_cpu, idxs_cpu in micro_batches:
            loss, n_b = _compute_loss(imgs_cpu, lbls_cpu, idxs_cpu)
            scaler.scale(loss / n_micro).backward()
            loss_total += float(loss.detach()) * n_b
            n_studies += n_b
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= old_scale
        if updated:
            ema_update(ema, model, ema_decay)
        return loss_total, n_studies, updated

    # SAM 第一遍：跨所有微批累计梯度并保留干净 BN 统计量
    first_loss_total, n_studies = 0.0, 0
    for imgs_cpu, lbls_cpu, idxs_cpu in micro_batches:
        loss, n_b = _compute_loss(imgs_cpu, lbls_cpu, idxs_cpu)
        scaler.scale(loss / n_micro).backward()
        first_loss_total += float(loss.detach()) * n_b
        n_studies += n_b

    params = [p for p in model.parameters() if p.grad is not None]
    grad_norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in params]))
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        scaler.update(new_scale=scaler.get_scale() / 2.0)
        return first_loss_total, n_studies, False

    deltas = []
    with torch.no_grad():
        scale = sam_rho / grad_norm.clamp_min(1e-12)
        for p in params:
            delta = p.grad * scale
            p.add_(delta)
            deltas.append(delta)

    bn_snapshot = [
        (buf, buf.clone())
        for name, buf in model.named_buffers()
        if "running_" in name or "num_batches_tracked" in name
    ]
    optimizer.zero_grad(set_to_none=True)
    second_loss_total = 0.0
    try:
        for imgs_cpu, lbls_cpu, idxs_cpu in micro_batches:
            loss, n_b = _compute_loss(imgs_cpu, lbls_cpu, idxs_cpu)
            scaler.scale(loss / n_micro).backward()
            second_loss_total += float(loss.detach()) * n_b
    finally:
        with torch.no_grad():
            for p, delta in zip(params, deltas):
                p.sub_(delta)
            for buf, orig in bn_snapshot:
                buf.copy_(orig)

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= old_scale
    if updated:
        ema_update(ema, model, ema_decay)
    return second_loss_total, n_studies, updated


@torch.inference_mode()
def evaluate_model(model, loader, device, use_fp16=True, use_cl=False):
    """在隔离验证集上评估单模型，返回 (国赛指标字典, logits, probs, labels)。"""
    model.eval()
    all_targets, all_logits, all_probs = [], [], []
    amp_on = bool(use_fp16 and device.type == "cuda")
    hb = Heartbeat("验证集评估", len(loader.dataset))
    for images, targets, indices, _, _, _ in loader:
        imgs_dev = (
            images.to(device, non_blocking=True, memory_format=torch.channels_last)
            if use_cl
            else images.to(device, non_blocking=True)
        )
        idxs_dev = indices.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_on):
            raw_logits = model(imgs_dev, study_index=idxs_dev) if getattr(model, "head_type", "") == "mv_mldecoder" else model(imgs_dev)
        pooled = pool_study_logits(raw_logits.float(), idxs_dev, len(targets))
        probs = torch.sigmoid(pooled)
        all_targets.append(targets.numpy())
        all_logits.append(pooled.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        hb.update(sum(len(x) for x in all_targets))

    y_true = np.concatenate(all_targets, axis=0)
    y_logits = np.concatenate(all_logits, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    metrics = evaluate_finals_metrics(y_true, y_prob, gate=0.5)
    best_gate, best_f1 = search_best_gate(y_true, y_prob)
    metrics["best_gate"] = best_gate
    metrics["best_weighted_f1"] = best_f1
    return metrics, y_logits, y_prob, y_true


def _write_metrics_csv(path, history):
    if not history:
        return
    fields = list(history[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def train_fold(fold_id, train_groups, val_groups, cfg, out_dir, device,
               pretrain_dir=None, pretrain_path=None, resume=False):
    """严格训练单个隔离折子模型（自动校验零 Study / 零患者泄漏，按官方主指标保存最优权重）。"""
    train_subjects = {g["subject"] for g in train_groups}
    val_subjects = {g["subject"] for g in val_groups}
    train_studies = {g["study"] for g in train_groups}
    val_studies = {g["study"] for g in val_groups}
    if train_studies & val_studies:
        raise ValueError("违规拦截：训练集与验证集存在重复 Study_id！")
    if cfg.get("mode", "patient_kfold") == "patient_kfold" and (train_subjects & val_subjects):
        raise ValueError("违规拦截：患者分组交叉验证中训练集与验证集存在重复 Subject_id！")

    if cfg.get("num_threads"):
        torch.set_num_threads(int(cfg["num_threads"]))

    arch = str(cfg["arch"]).lower()
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    grad_accum = max(1, int(cfg.get("grad_accum", 1)))
    image_size = int(cfg.get("image_size", 384))
    fold_seed = int(cfg.get("seed", 20261201)) + fold_id * 101
    freeze_until = int(cfg.get("freeze_until", 0) or 0)
    init_model_pt = cfg.get("init_model_pt")
    init_member = cfg.get("init_member")

    set_seed(fold_seed)
    mixup_rng = np.random.default_rng(fold_seed + 1010)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.get("run_name", "").strip()
    tag = f"{run_name}_fold{fold_id}_{arch}" if run_name else f"fold{fold_id}_{arch}"
    resume_path = out_dir / f"{tag}_resume.pth"
    best_path = out_dir / f"{tag}_best.pth"
    log_path = out_dir / f"{tag}_train_log.json"
    csv_path = out_dir / f"{tag}_metrics.csv"

    head_type = str(cfg.get("head_type", "linear")).lower()
    drop_path = cfg.get("drop_path")
    img_sz = int(cfg.get("image_size", 384))
    mixstyle_p = float(cfg.get("mixstyle_p", 0.0) or 0.0)
    if init_model_pt:
        model, pretrain_sha256 = create_model(
            arch=arch,
            pretrained=False,
            dropout=float(cfg.get("dropout", 0.2)),
            pretrain_dir=pretrain_dir,
            pretrain_path=pretrain_path,
            head_type=head_type,
            drop_path_rate=drop_path,
            image_size=img_sz,
            mixstyle_p=mixstyle_p,
        )
        init_ckpt = torch.load(str(init_model_pt), map_location="cpu", weights_only=False)
        if "members" in init_ckpt:
            mem_key = init_member or next(iter(init_ckpt["members"].keys()))
            init_state = init_ckpt["members"][mem_key]
            print(f"[init] 从部署包 {init_model_pt} 加载成员 {mem_key!r} 继续训练", flush=True)
        elif "best_state" in init_ckpt:
            init_state = init_ckpt["best_state"]
            print(f"[init] 从检查点 {init_model_pt} 加载 best_state 继续训练", flush=True)
        else:
            init_state = init_ckpt
            print(f"[init] 从权重字典 {init_model_pt} 加载继续训练", flush=True)
        load_mode = load_state_flexible(model, init_state)
        print(f"[init] 权重加载模式: {load_mode} (head_type={head_type})", flush=True)
    else:
        model, pretrain_sha256 = create_model(
            arch=arch,
            pretrained=True,
            dropout=float(cfg.get("dropout", 0.2)),
            pretrain_dir=pretrain_dir,
            pretrain_path=pretrain_path,
            head_type=head_type,
            drop_path_rate=drop_path,
            image_size=img_sz,
            mixstyle_p=mixstyle_p,
        )

    if freeze_until > 0 and hasattr(model, "features"):
        for idx in range(min(freeze_until, len(model.features))):
            for p in model.features[idx].parameters():
                p.requires_grad = False
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[freeze] 冻结 features[:{freeze_until}], 可训练参数 {n_trainable / 1e6:.2f}M", flush=True)

    use_cl = device.type == "cuda" and "swin" not in arch
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = model.to(device, memory_format=torch.channels_last) if use_cl else model.to(device)
    ema = copy.deepcopy(model).eval()
    optimizer = make_optimizer(
        model,
        head_lr=float(cfg.get("head_lr", 5e-4)),
        backbone_lr=float(cfg.get("backbone_lr", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = build_criterion(cfg, train_groups, device)

    num_workers = int(cfg.get("num_workers", 4))
    loader_kw = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_studies,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kw["prefetch_factor"] = 2

    soft_labels_pt = cfg.get("soft_labels_pt")
    distill_alpha = float(cfg.get("distill_alpha", 0.0) or 0.0)
    teacher_logits_pt = cfg.get("teacher_logits_pt")
    kd_weight = float(cfg.get("kd_weight", 0.0) or 0.0)
    kd_temp = float(cfg.get("kd_temp", 2.0) or 2.0)
    train_groups_eff = train_groups
    if soft_labels_pt and distill_alpha > 0:
        soft_map = torch.load(str(soft_labels_pt), map_location="cpu", weights_only=False)
        train_groups_eff = []
        matched = 0
        for g in train_groups:
            g_copy = dict(g)
            sp = soft_map.get(g["study"])
            if sp is not None:
                hard = np.asarray(g["labels"], dtype=np.float32)
                soft = np.asarray(sp, dtype=np.float32)
                g_copy["labels"] = ((1.0 - distill_alpha) * hard + distill_alpha * soft).astype(np.float32)
                matched += 1
            train_groups_eff.append(g_copy)
        print(f"[distill] 合规自蒸馏软标签命中 {matched}/{len(train_groups)} 个训练 Study (alpha={distill_alpha})", flush=True)
    if teacher_logits_pt and kd_weight > 0:
        tlog_map = torch.load(str(teacher_logits_pt), map_location="cpu", weights_only=False)
        new_eff = []
        matched = 0
        for g in train_groups_eff:
            g_copy = dict(g)
            hard = np.asarray(g["labels"][:10], dtype=np.float32)
            tz = tlog_map.get(g["study"])
            if tz is not None:
                tz_arr = np.asarray(tz, dtype=np.float32)[:10]
                matched += 1
            else:
                p_clip = np.clip(hard, 1e-4, 1.0 - 1e-4)
                tz_arr = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
            g_copy["labels"] = np.concatenate([hard, tz_arr], axis=0).astype(np.float32)
            new_eff.append(g_copy)
        train_groups_eff = new_eff
        print(f"[logit-kd] Logit 蒸馏命中 {matched}/{len(train_groups)} 个训练 Study (w={kd_weight}, T={kd_temp})", flush=True)

    balanced_power = float(cfg.get("balanced_power", 0.0) or 0.0)
    finals_weight = float(cfg.get("finals_weight", 1.0) or 1.0)
    subsample_ratio = float(cfg.get("subsample_ratio", 1.0) or 1.0)
    label_smoothing = float(cfg.get("label_smoothing", 0.0) or 0.0)
    num_epoch_samples = (
        max(64, int(round(len(train_groups) * subsample_ratio)))
        if 0.0 < subsample_ratio < 1.0
        else len(train_groups)
    )
    sampler = None
    shuffle_train = True
    if balanced_power > 0 or abs(finals_weight - 1.0) > 1e-6 or 0.0 < subsample_ratio < 1.0:
        lbl_mat = np.stack([g["labels"][:9] for g in train_groups], axis=0)
        cls_cnt = np.maximum(lbl_mat.sum(axis=0), 1.0)
        mean_cnt = float(cls_cnt.mean())
        sample_w = []
        for g in train_groups:
            w = 1.0
            if balanced_power > 0:
                pos_idx = np.where(g["labels"][:9] > 0.5)[0]
                if len(pos_idx) > 0:
                    w = max((mean_cnt / float(cls_cnt[c])) ** balanced_power for c in pos_idx)
                    w = min(max(w, 1.0), 3.0)
            if abs(finals_weight - 1.0) > 1e-6 and "人工智能_决赛" in str(g["views"][0]["path"]):
                w *= finals_weight
            sample_w.append(w)
        # 当 subsample_ratio < 1.0 时采用无放回分层动态子采样（每轮随机失活冗余多数阴性，同时优先保留长尾罕见类与决赛域）
        use_replace = not (0.0 < subsample_ratio < 1.0)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=num_epoch_samples,
            replacement=use_replace,
        )
        shuffle_train = False
        print(
            f"[sampler] 启用均衡/域加权动态子采样 (power={balanced_power}, finals_w={finals_weight}, "
            f"subsample={subsample_ratio:.3f} -> {num_epoch_samples}/{len(train_groups)}, replace={use_replace}, max_w={max(sample_w):.2f})",
            flush=True,
        )

    train_loader = DataLoader(
        StudyDataset(
            train_groups_eff,
            train=True,
            size=image_size,
            max_train_views=int(cfg.get("max_train_views", 2)),
            random_erasing_p=float(cfg.get("random_erasing", 0.0)),
            aug_strength=str(cfg.get("aug_strength", "default")),
        ),
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        drop_last=False,
        **loader_kw,
    )
    val_loader = DataLoader(
        StudyDataset(val_groups, train=False, size=image_size),
        batch_size=max(1, int(cfg.get("val_batch_size", batch_size))),
        shuffle=False,
        **loader_kw,
    )

    val_study_ids = [g["study"] for g in val_groups]
    train_study_ids = [g["study"] for g in train_groups]
    val_labels_ref = np.stack([g["labels"] for g in val_groups], axis=0)

    start_epoch = 0
    best_main = -1.0
    best_metrics = None
    best_state = None
    best_val_logits = None
    best_val_probs = None
    history = []

    if resume and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("val_study_ids") != val_study_ids:
            raise ValueError("续训断点的验证集 Study 划分与当前不一致，拒绝混用！")
        model.load_state_dict(saved["model"], strict=True)
        ema.load_state_dict(saved["ema"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"])
        best_main = float(saved["best_main"])
        best_metrics = saved.get("best_metrics")
        best_state = saved.get("best_state")
        best_val_logits = saved.get("best_val_logits")
        best_val_probs = saved.get("best_val_probs")
        history = saved.get("history", [])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if torch.cuda.is_available() and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        mixup_rng.bit_generator.state = saved["mixup_rng"]
        print(
            f"[resume] 恢复 {resume_path.name}: 已完成 {start_epoch}/{epochs} 轮, 最佳 Main={best_main:.6f}",
            flush=True,
        )
        if start_epoch >= epochs and best_path.is_file():
            print(f"[fold {fold_id} 跳过] 已完成全部 {epochs}/{epochs} 轮，复用 {best_path}", flush=True)
            return best_path

    sam_rho = float(cfg.get("sam_rho", 0.05))
    ema_decay = float(cfg.get("ema_decay", 0.999))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.2))
    warmup_epochs = int(cfg.get("warmup_epochs", 2))

    print(
        f"[fold {fold_id}] arch={arch}, loss={cfg.get('loss')}, sam_rho={sam_rho}, "
        f"bs={batch_size}x{grad_accum}={batch_size * grad_accum}, img={image_size}, "
        f"train={len(train_groups)} ({len(train_subjects)} subj), "
        f"val={len(val_groups)} ({len(val_subjects)} subj), seed={fold_seed}",
        flush=True,
    )

    def _save_best_payload(epoch_num, metrics_d, state_d, logits_a, probs_a):
        payload = {
            "format": "finals_submodel_v1",
            "member_name": tag,
            "backbone": arch,
            "head_type": head_type,
            "dropout": float(cfg.get("dropout", 0.2)),
            "image_size": image_size,
            "fold": fold_id,
            "n_folds": int(cfg.get("n_folds", 3)) if cfg.get("mode") == "patient_kfold" else 1,
            "mode": cfg.get("mode", "patient_kfold"),
            "epoch": epoch_num,
            "seed": fold_seed,
            "loss": cfg.get("loss"),
            "pretrained_url": BACKBONE_SPECS[arch]["url"],
            "pretrained_filename": BACKBONE_SPECS[arch]["filename"],
            "pretrained_sha256": pretrain_sha256,
            "pretrained_license": BACKBONE_SPECS[arch]["license"],
            "train_studies": len(train_groups),
            "val_studies": len(val_groups),
            "train_study_ids": train_study_ids,
            "val_study_ids": val_study_ids,
            "val_labels": val_labels_ref.astype(np.float32),
            "best_state": state_d,
            "best_val_logits": logits_a,
            "best_val_probs": probs_a,
            "metrics": metrics_d,
            "config": dict(cfg),
            "created_at": datetime.now().isoformat(),
        }
        tmp_best = best_path.with_suffix(".pth.tmp")
        torch.save(payload, tmp_best)
        os.replace(tmp_best, best_path)

    if init_model_pt and start_epoch == 0:
        init_metrics, init_logits, init_probs, _ = evaluate_model(ema, val_loader, device, use_cl=use_cl)
        best_main = float(init_metrics["main_score"])
        best_metrics = init_metrics
        best_state = cpu_copy(ema.state_dict())
        best_val_logits = init_logits.astype(np.float32)
        best_val_probs = init_probs.astype(np.float32)
        _save_best_payload(0, best_metrics, best_state, best_val_logits, best_val_probs)
        print(
            f"[init eval] ep=0 | Main={best_main:.6f} "
            f"(AUC={init_metrics['macro_auc']:.6f}, AP={init_metrics['macro_pr_auc']:.6f}) | "
            f"best_wF1@{init_metrics['best_gate']}={init_metrics['best_weighted_f1']:.6f}",
            flush=True,
        )

    est_steps_per_ep = max(1, math.ceil(num_epoch_samples / float(max(1, batch_size * grad_accum))))
    total_opt_steps = max(1, epochs * est_steps_per_ep)
    total_warmup_steps = min(450, max(60, est_steps_per_ep // 2)) if warmup_epochs > 0 else 0
    min_lr_r = float(cfg.get("min_lr_ratio", 0.05))

    def _step_lr_factor(g_step):
        if total_warmup_steps > 0 and g_step < total_warmup_steps:
            return float(g_step + 1) / float(total_warmup_steps)
        denom = float(max(total_opt_steps - total_warmup_steps, 1))
        prog = min(max(g_step - total_warmup_steps, 0), denom) / denom
        return min_lr_r + (1.0 - min_lr_r) * 0.5 * (1.0 + math.cos(math.pi * prog))

    for epoch in range(start_epoch, epochs):
        t0 = time.monotonic()
        model.train()
        if freeze_until > 0 and hasattr(model, "features"):
            for idx in range(min(freeze_until, len(model.features))):
                model.features[idx].eval()

        hb = Heartbeat(f"fold{fold_id} ep {epoch + 1}/{epochs}", num_epoch_samples)
        seen, loss_sum, steps = 0, 0.0, 0
        buffer = []
        for images, targets, indices, signatures, _, _ in train_loader:
            images, targets = apply_study_mixup(images, targets, indices, signatures, mixup_alpha, mixup_rng)
            buffer.append((images, targets, indices))
            if len(buffer) >= grad_accum:
                cur_factor = _step_lr_factor(epoch * est_steps_per_ep + steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * cur_factor
                step_loss, step_n, updated = _step_macro_batch(
                    model, ema, optimizer, scaler, buffer, criterion, sam_rho, ema_decay, device,
                    use_cl=use_cl, kd_weight=kd_weight, kd_temp=kd_temp, label_smoothing=label_smoothing,
                )
                buffer.clear()
                seen += step_n
                loss_sum += step_loss
                steps += int(updated)
                hb.update(seen, f"loss={loss_sum / max(seen, 1):.5f}, steps={steps}")
        if buffer:
            cur_factor = _step_lr_factor(epoch * est_steps_per_ep + steps)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * cur_factor
            step_loss, step_n, updated = _step_macro_batch(
                model, ema, optimizer, scaler, buffer, criterion, sam_rho, ema_decay, device,
                use_cl=use_cl, kd_weight=kd_weight, kd_temp=kd_temp, label_smoothing=label_smoothing,
            )
            buffer.clear()
            seen += step_n
            loss_sum += step_loss
            steps += int(updated)
            hb.update(seen, f"loss={loss_sum / max(seen, 1):.5f}, steps={steps}")

        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_metrics, val_logits, val_probs, _ = evaluate_model(ema, val_loader, device, use_cl=use_cl)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        main_score = val_metrics["main_score"]
        improved = main_score > best_main
        if improved:
            best_main = main_score
            best_metrics = val_metrics
            best_state = cpu_copy(ema.state_dict())
            best_val_logits = val_logits.astype(np.float32)
            best_val_probs = val_probs.astype(np.float32)
            _save_best_payload(epoch + 1, best_metrics, best_state, best_val_logits, best_val_probs)

        elapsed = time.monotonic() - t0
        rec = {
            "epoch": epoch + 1,
            "train_loss": round(loss_sum / max(seen, 1), 6),
            "steps": steps,
            "lr_backbone": round(optimizer.param_groups[0]["lr"], 8),
            "main_score": round(main_score, 6),
            "macro_auc": round(val_metrics["macro_auc"], 6),
            "macro_pr_auc": round(val_metrics["macro_pr_auc"], 6),
            "weighted_f1_05": round(val_metrics["weighted_f1"], 6),
            "best_gate": val_metrics["best_gate"],
            "best_weighted_f1": round(val_metrics["best_weighted_f1"], 6),
            "improved": int(improved),
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"[fold {fold_id} ep {epoch + 1:02d}/{epochs:02d}] "
            f"loss={rec['train_loss']:.5f} | "
            f"Main={main_score:.6f} (AUC={val_metrics['macro_auc']:.6f}, AP={val_metrics['macro_pr_auc']:.6f}) | "
            f"wF1@0.5={val_metrics['weighted_f1']:.6f}, best_wF1@{val_metrics['best_gate']}={val_metrics['best_weighted_f1']:.6f} | "
            f"{'★ NEW BEST' if improved else 'keep'} ({elapsed:.1f}s)",
            flush=True,
        )

        # 保存完整断点与日志
        resume_payload = {
            "epoch": epoch + 1,
            "model": cpu_copy(model.state_dict()),
            "ema": cpu_copy(ema.state_dict()),
            "optimizer": cpu_copy(optimizer.state_dict()),
            "scaler": scaler.state_dict(),
            "best_main": best_main,
            "best_metrics": best_metrics,
            "best_state": best_state,
            "best_val_logits": best_val_logits,
            "best_val_probs": best_val_probs,
            "val_study_ids": val_study_ids,
            "history": history,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "mixup_rng": copy.deepcopy(mixup_rng.bit_generator.state),
        }
        tmp_resume = resume_path.with_suffix(".pth.tmp")
        torch.save(resume_payload, tmp_resume)
        os.replace(tmp_resume, resume_path)

        log_path.write_text(
            json.dumps(
                {
                    "tag": tag,
                    "config": cfg,
                    "fold_seed": fold_seed,
                    "best_main": best_main,
                    "best_metrics": best_metrics,
                    "history": history,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_metrics_csv(csv_path, history)

    if cfg.get("weight_soup", True) and best_state is not None and epochs >= 2:
        current_ema = cpu_copy(ema.state_dict())
        mixed = {}
        for k, v in current_ema.items():
            mixed[k] = torch.lerp(best_state[k], v, 0.5) if v.is_floating_point() else v
        ema.load_state_dict(mixed, strict=True)
        soup_metrics, soup_logits, soup_probs, _ = evaluate_model(ema, val_loader, device, use_cl=use_cl)
        if soup_metrics["main_score"] > best_main:
            best_main = float(soup_metrics["main_score"])
            best_metrics = soup_metrics
            best_state = mixed
            best_val_logits = soup_logits.astype(np.float32)
            best_val_probs = soup_probs.astype(np.float32)
            _save_best_payload(epochs, best_metrics, best_state, best_val_logits, best_val_probs)
            print(f"[soup] 权重平均提升至 Main={best_main:.6f} (AUC={best_metrics['macro_auc']:.6f}, AP={best_metrics['macro_pr_auc']:.6f})", flush=True)

    print(f"[fold {fold_id} 完成] 最佳 Main={best_main:.6f} -> {best_path}", flush=True)
    return best_path
