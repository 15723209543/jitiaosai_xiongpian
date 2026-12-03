"""国赛多标签长尾损失函数集合：BCE、类别加权 BCE、ASL、Focal 与 TwoWayLoss。"""

import numpy as np
import torch
from torch import nn


class AsymmetricLoss(nn.Module):
    """ICCV 2021 ASL；默认提供温和参数以缓解长尾概率校准偏移（利于 PR-AUC 与单阈值 F1）。"""

    def __init__(self, gamma_neg=2.0, gamma_pos=0.0, clip=0.02, eps=1e-8):
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits.float())
        neg = (1.0 - probs + self.clip).clamp(max=1.0)
        loss = (
            targets * torch.log(probs.clamp_min(self.eps))
            + (1.0 - targets) * torch.log(neg.clamp_min(self.eps))
        )
        with torch.no_grad():
            correct = probs * targets + neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            focus = (1.0 - correct).clamp_min(0.0).pow(gamma)
        return -(loss * focus).mean()


class MultiLabelFocalLoss(nn.Module):
    """二值多标签 Focal Loss，聚焦罕见病灶难样本（支持可选 pos_weight）。"""

    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits, targets):
        logits_f = logits.float()
        targets_f = targets.float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits_f, targets_f, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits_f)
        p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        focus = (1.0 - p_t).clamp_min(0.0).pow(self.gamma)
        return (focus * bce).mean()


class TwoWayLoss(nn.Module):
    """沿用原项目 CVPR 2023 类别/样本双向排序损失（需要二值标签，不可与 MixUp 同开）。"""

    def __init__(self, positive_temperature=4.0, negative_temperature=1.0):
        super().__init__()
        self.positive_temperature = float(positive_temperature)
        self.negative_temperature = float(negative_temperature)

    def forward(self, logits, targets):
        values = logits.float()
        positive = targets > 0.5
        negative = ~positive
        terms = []
        for axis in (0, 1):
            usable = positive.any(dim=axis) & negative.any(dim=axis)
            if not usable.any():
                continue
            hard_pos = (
                torch.logsumexp(
                    (-values / self.positive_temperature).masked_fill(~positive, -1e4), dim=axis
                )
                * self.positive_temperature
            )
            hard_neg = (
                torch.logsumexp(
                    (values / self.negative_temperature).masked_fill(~negative, -1e4), dim=axis
                )
                * self.negative_temperature
            )
            terms.append(nn.functional.softplus(hard_pos[usable] + hard_neg[usable]).mean())
        if not terms:
            return nn.functional.binary_cross_entropy_with_logits(values, targets.float())
        return sum(terms)


def compute_pos_weights(train_groups, max_weight=4.0):
    """仅基于当前折训练集统计 sqrt((N - n+) / n+)，上限 max_weight。"""
    targets = torch.as_tensor(np.stack([g["labels"] for g in train_groups]), dtype=torch.float32)
    counts = targets.sum(dim=0)
    total = float(len(targets))
    weights = ((total - counts) / counts.clamp_min(1.0)).sqrt().clamp(1.0, max_weight)
    return torch.where(counts > 0, weights, torch.full_like(weights, max_weight))


class PairwiseRankingLoss(nn.Module):
    """批内成对排序损失（支持 MixUp 软标签），直接优化各类 ROC-AUC 与高分端 PR-AUC。"""

    def __init__(self, eval_classes=9, margin=0.0, min_diff=0.25):
        super().__init__()
        self.eval_classes = int(eval_classes)
        self.margin = float(margin)
        self.min_diff = float(min_diff)

    def forward(self, logits, targets):
        z = logits.float()[:, : self.eval_classes]
        y = targets.float()[:, : self.eval_classes]
        # (B, 1, C) - (1, B, C) -> (B, B, C)
        y_diff = y.unsqueeze(1) - y.unsqueeze(0)
        mask = y_diff > self.min_diff
        if not mask.any():
            return z.sum() * 0.0
        z_diff = z.unsqueeze(1) - z.unsqueeze(0)
        pair_loss = nn.functional.softplus(self.margin - z_diff)
        # 按类平均，避免常见类主导梯度，重点拉高罕见类 AUC / PR-AUC
        class_losses = []
        for c in range(z.shape[1]):
            cm = mask[:, :, c]
            if cm.any():
                class_losses.append(pair_loss[:, :, c][cm].mean())
        if not class_losses:
            return z.sum() * 0.0
        return torch.stack(class_losses).mean()


class HybridASLRankLoss(nn.Module):
    """ASL + 成对排序损失联合优化：兼顾概率校准（PR-AUC/wF1）与全局排序（Macro-AUC）。"""

    def __init__(self, gamma_neg=2.0, gamma_pos=0.0, clip=0.02, rank_weight=0.25):
        super().__init__()
        self.asl = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
        self.rank = PairwiseRankingLoss(eval_classes=9, margin=0.5, min_diff=0.25)
        self.rank_weight = float(rank_weight)

    def forward(self, logits, targets):
        return self.asl(logits, targets) + self.rank_weight * self.rank(logits, targets)


def build_criterion(cfg, train_groups, device):
    """根据配置构造多标签损失函数。"""
    loss_name = str(cfg.get("loss", "bce_weighted")).lower()
    max_pw = float(cfg.get("max_pos_weight", 4.0))
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_name == "bce_weighted":
        pw = compute_pos_weights(train_groups, max_weight=max_pw).to(device)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss_name == "asl":
        return AsymmetricLoss(
            gamma_neg=float(cfg.get("asl_gamma_neg", 2.0)),
            gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
            clip=float(cfg.get("asl_clip", 0.02)),
        )
    if loss_name == "asl_rank":
        return HybridASLRankLoss(
            gamma_neg=float(cfg.get("asl_gamma_neg", 2.0)),
            gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
            clip=float(cfg.get("asl_clip", 0.02)),
            rank_weight=float(cfg.get("rank_weight", 0.25)),
        )
    if loss_name == "focal":
        pw = compute_pos_weights(train_groups, max_weight=max_pw).to(device)
        return MultiLabelFocalLoss(gamma=float(cfg.get("focal_gamma", 2.0)), pos_weight=pw).to(device)
    if loss_name == "twoway":
        if float(cfg.get("mixup_alpha", 0.0)) > 0:
            raise ValueError("TwoWayLoss 需要二值标签，请设置 mixup_alpha=0")
        return TwoWayLoss(
            positive_temperature=float(cfg.get("twoway_pos_temp", 4.0)),
            negative_temperature=float(cfg.get("twoway_neg_temp", 1.0)),
        )
    raise ValueError(f"不支持的损失函数：{loss_name}")
