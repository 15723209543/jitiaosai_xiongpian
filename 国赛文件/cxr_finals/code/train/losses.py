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
    """ASL + 成对排序损失（+ 可选第10类互斥约束）联合优化：兼顾概率校准（PR-AUC/wF1）与全局排序（Macro-AUC）。"""

    def __init__(self, gamma_neg=2.0, gamma_pos=0.0, clip=0.02, rank_weight=0.25, disjoint_weight=0.0):
        super().__init__()
        self.asl = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
        self.rank = PairwiseRankingLoss(eval_classes=9, margin=0.5, min_diff=0.25)
        self.rank_weight = float(rank_weight)
        self.disjoint_weight = float(disjoint_weight)

    def forward(self, logits, targets):
        loss = self.asl(logits, targets) + self.rank_weight * self.rank(logits, targets)
        if self.disjoint_weight > 0 and logits.shape[1] >= 10:
            abn_target = (1.0 - targets.float()[:, 9]).clamp(0.0, 1.0)
            max_abn_logit = logits.float()[:, :9].max(dim=1).values
            loss = loss + self.disjoint_weight * nn.functional.binary_cross_entropy_with_logits(
                max_abn_logit, abn_target
            )
        return loss


class BankedASLRankLoss(nn.Module):
    """CCF-A/B 多标签长尾混合损失：ASL + 批内成对AUC排序 + 第10类互斥正则（TwoWay 可选）。"""

    def __init__(
        self,
        gamma_neg=2.0,
        gamma_pos=0.0,
        clip=0.02,
        rank_weight=0.25,
        bank_size=512,
        disjoint_weight=0.03,
        twoway_weight=0.0,
    ):
        super().__init__()
        self.asl = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
        self.rank = PairwiseRankingLoss(eval_classes=9, margin=0.5, min_diff=0.25)
        self.rank_weight = float(rank_weight)
        self.disjoint_weight = float(disjoint_weight)
        self.twoway_weight = float(twoway_weight)
        self.pos_temp = 2.0
        self.neg_temp = 1.0

    def _twoway_9(self, logits_9, targets_9):
        values = logits_9
        positive = targets_9 > 0.4
        negative = targets_9 < 0.1
        terms = []
        for axis in (0, 1):
            usable = positive.any(dim=axis) & negative.any(dim=axis)
            if not usable.any():
                continue
            hard_pos = (
                torch.logsumexp(
                    (-values / self.pos_temp).masked_fill(~positive, -1e4), dim=axis
                )
                * self.pos_temp
            )
            hard_neg = (
                torch.logsumexp(
                    (values / self.neg_temp).masked_fill(~negative, -1e4), dim=axis
                )
                * self.neg_temp
            )
            terms.append(nn.functional.softplus(hard_pos[usable] + hard_neg[usable]).mean())
        if not terms:
            return values.sum() * 0.0
        return sum(terms) / len(terms)

    def forward(self, logits, targets):
        base = self.asl(logits, targets)
        z_9 = logits.float()[:, :9]
        y_9 = targets.float()[:, :9]
        rank_loss = self.rank(logits, targets) if self.rank_weight > 0 else (z_9.sum() * 0.0)
        tw_loss = self._twoway_9(z_9, y_9) if self.twoway_weight > 0 else (z_9.sum() * 0.0)

        disjoint_loss = z_9.sum() * 0.0
        if self.disjoint_weight > 0 and logits.shape[1] >= 10:
            abn_target = (1.0 - targets.float()[:, 9]).clamp(0.0, 1.0)
            max_abn_logit = z_9.max(dim=1).values
            disjoint_loss = nn.functional.binary_cross_entropy_with_logits(max_abn_logit, abn_target)

        return base + self.rank_weight * rank_loss + self.twoway_weight * tw_loss + self.disjoint_weight * disjoint_loss


class BankedAPRankLoss(nn.Module):
    """NeurIPS SOAP/Smooth-AP 启发式 FIFO 记忆库 AUPRC 代理损失 + 批内成对排序损失。

    维护最近 bank_size 个样本的脱离梯度（经 [-6, 6] 截断防离群值放大）(logits, targets) 循环队列，
    使 batch=4~8 中的每一个罕见类（第 1/2/3/4 类）正样本都能与近 1000 个真实阴性计算有界可微 Smooth-AP，
    直接最大化 Macro-PR-AUC，同时配合批内 PairwiseRanking 与 ASL 稳定收敛。
    """

    def __init__(
        self,
        gamma_neg=2.0,
        gamma_pos=0.0,
        clip=0.02,
        rank_weight=0.25,
        ap_weight=0.25,
        bank_size=1024,
        tau=0.5,
        disjoint_weight=0.03,
    ):
        super().__init__()
        self.asl = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
        self.rank = PairwiseRankingLoss(eval_classes=9, margin=0.5, min_diff=0.25)
        self.rank_weight = float(rank_weight)
        self.ap_weight = float(ap_weight)
        self.bank_size = int(bank_size)
        self.tau = float(tau)
        self.disjoint_weight = float(disjoint_weight)
        self.register_buffer("bank_logits", torch.zeros(self.bank_size, 9, dtype=torch.float32))
        self.register_buffer("bank_targets", torch.zeros(self.bank_size, 9, dtype=torch.float32))
        self.register_buffer("bank_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("bank_filled", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _enqueue(self, z9, y9):
        n = int(z9.shape[0])
        if n <= 0:
            return
        z_det = torch.nan_to_num(z9.detach().float(), nan=0.0, posinf=6.0, neginf=-6.0).clamp(-6.0, 6.0)
        y_det = y9.detach().float()
        if n >= self.bank_size:
            self.bank_logits.copy_(z_det[-self.bank_size :])
            self.bank_targets.copy_(y_det[-self.bank_size :])
            self.bank_ptr.zero_()
            self.bank_filled.fill_(self.bank_size)
            return
        ptr = int(self.bank_ptr.item())
        end = ptr + n
        if end <= self.bank_size:
            self.bank_logits[ptr:end].copy_(z_det)
            self.bank_targets[ptr:end].copy_(y_det)
        else:
            first = self.bank_size - ptr
            self.bank_logits[ptr:].copy_(z_det[:first])
            self.bank_targets[ptr:].copy_(y_det[:first])
            self.bank_logits[: n - first].copy_(z_det[first:])
            self.bank_targets[: n - first].copy_(y_det[first:])
        self.bank_ptr.fill_((ptr + n) % self.bank_size)
        self.bank_filled.fill_(min(self.bank_size, int(self.bank_filled.item()) + n))

    def forward(self, logits, targets):
        base = self.asl(logits, targets)
        z9 = logits.float()[:, :9]
        y9 = targets.float()[:, :9]

        rank_term = self.rank(logits, targets) if self.rank_weight > 0 else (z9.sum() * 0.0)

        ap_losses = []
        if self.ap_weight > 0:
            filled = int(self.bank_filled.item())
            z9_c = z9.clamp(-8.0, 8.0)
            if filled > 0:
                all_z = torch.cat([z9_c, self.bank_logits[:filled]], dim=0)
                all_y = torch.cat([y9, self.bank_targets[:filled]], dim=0)
            else:
                all_z, all_y = z9_c, y9
            for c in range(9):
                cur_pos_mask = y9[:, c] > 0.6
                if not cur_pos_mask.any():
                    continue
                all_neg_mask = all_y[:, c] < 0.15
                if not all_neg_mask.any():
                    continue
                z_pos = z9_c[cur_pos_mask, c]
                all_pos_mask = all_y[:, c] > 0.6
                z_pos_all = all_z[all_pos_mask, c]
                z_neg_all = all_z[all_neg_mask, c]
                pos_above = torch.sigmoid((z_pos_all.unsqueeze(0) - z_pos.unsqueeze(1)) / self.tau).sum(dim=1) + 0.5
                neg_above = torch.sigmoid((z_neg_all.unsqueeze(0) - z_pos.unsqueeze(1)) / self.tau).sum(dim=1)
                ap_est = pos_above / (pos_above + neg_above).clamp_min(1e-6)
                ap_losses.append((1.0 - ap_est).mean())

        if self.training and torch.is_grad_enabled():
            self._enqueue(z9, y9)

        ap_term = torch.stack(ap_losses).mean() if ap_losses else (z9.sum() * 0.0)

        disjoint_loss = z9.sum() * 0.0
        if self.disjoint_weight > 0 and logits.shape[1] >= 10:
            abn_target = (1.0 - targets.float()[:, 9]).clamp(0.0, 1.0)
            max_abn_logit = z9.max(dim=1).values
            disjoint_loss = nn.functional.binary_cross_entropy_with_logits(max_abn_logit, abn_target)

        return base + self.rank_weight * rank_term + self.ap_weight * ap_term + self.disjoint_weight * disjoint_loss


class HybridASLTwoWayRankLoss(nn.Module):
    """CCF-A 组合损失：ASL 概率校准 + 成对排序损失 + Kobayashi CVPR 2023 MixUp 兼容双向损失 + 无异常互斥项。

    对标签 1-9 同时施加样本内病灶对比（Sample-wise）与跨样本正负例软极值对比（Class-wise），
    使用平滑有界 logsumexp + softplus 直接拉升 PR-AUC 与 ROC-AUC。
    """

    def __init__(self, gamma_neg=2.0, gamma_pos=0.0, clip=0.02,
                 rank_weight=0.25, twoway_weight=0.12, disjoint_weight=0.03,
                 pos_temp=4.0, neg_temp=1.0):
        super().__init__()
        self.asl = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
        self.rank = PairwiseRankingLoss(eval_classes=9, margin=0.0, min_diff=0.25)
        self.rank_weight = float(rank_weight)
        self.twoway_weight = float(twoway_weight)
        self.disjoint_weight = float(disjoint_weight)
        self.pos_temp = float(pos_temp)
        self.neg_temp = float(neg_temp)

    def _safe_twoway_9c(self, z9, y9):
        vals = z9.float().clamp(-12.0, 12.0)
        pos = y9 > 0.65
        neg = y9 < 0.20
        terms = []
        for axis in (0, 1):
            usable = pos.any(dim=axis) & neg.any(dim=axis)
            if not usable.any():
                continue
            hard_pos = torch.logsumexp((-vals / self.pos_temp).masked_fill(~pos, -1e4), dim=axis) * self.pos_temp
            hard_neg = torch.logsumexp((vals / self.neg_temp).masked_fill(~neg, -1e4), dim=axis) * self.neg_temp
            terms.append(nn.functional.softplus(hard_pos[usable] + hard_neg[usable]).mean())
        return sum(terms) * 0.5 if terms else (vals.sum() * 0.0)

    def forward(self, logits, targets):
        base = self.asl(logits, targets)
        rank_term = self.rank(logits, targets) if self.rank_weight > 0 else (logits.sum() * 0.0)
        z9 = logits[:, :9].float()
        y9 = targets[:, :9].float()
        tw_term = self._safe_twoway_9c(z9, y9) if self.twoway_weight > 0 else (z9.sum() * 0.0)
        disjoint_loss = z9.sum() * 0.0
        if self.disjoint_weight > 0 and logits.shape[1] >= 10:
            abn_target = (1.0 - targets.float()[:, 9]).clamp(0.0, 1.0)
            max_abn_logit = z9.max(dim=1).values
            disjoint_loss = nn.functional.binary_cross_entropy_with_logits(max_abn_logit, abn_target)
        return base + self.rank_weight * rank_term + self.twoway_weight * tw_term + self.disjoint_weight * disjoint_loss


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
            disjoint_weight=float(cfg.get("disjoint_weight", 0.0)),
        )
    if loss_name == "asl_twoway_rank":
        return HybridASLTwoWayRankLoss(
            gamma_neg=float(cfg.get("asl_gamma_neg", 2.0)),
            gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
            clip=float(cfg.get("asl_clip", 0.02)),
            rank_weight=float(cfg.get("rank_weight", 0.25)),
            twoway_weight=float(cfg.get("twoway_weight", 0.12)),
            disjoint_weight=float(cfg.get("disjoint_weight", 0.03)),
        )
    if loss_name == "banked_asl_rank":
        return BankedASLRankLoss(
            gamma_neg=float(cfg.get("asl_gamma_neg", 2.0)),
            gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
            clip=float(cfg.get("asl_clip", 0.02)),
            rank_weight=float(cfg.get("rank_weight", 0.35)),
            bank_size=int(cfg.get("bank_size", 512)),
            disjoint_weight=float(cfg.get("disjoint_weight", 0.05)),
        ).to(device)
    if loss_name == "banked_ap_rank":
        return BankedAPRankLoss(
            gamma_neg=float(cfg.get("asl_gamma_neg", 2.0)),
            gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
            clip=float(cfg.get("asl_clip", 0.02)),
            rank_weight=float(cfg.get("rank_weight", 0.25)),
            ap_weight=float(cfg.get("ap_weight", 0.20)),
            bank_size=int(cfg.get("bank_size", 1024)),
            disjoint_weight=float(cfg.get("disjoint_weight", 0.03)),
        ).to(device)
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
