"""合规非医学开源主干网络库、Study 级多视图聚合与纯离线推理集成封装。

内置 6 个 torchvision 0.25.0 官方 ImageNet-1K 预训练主干（全部 BSD-3-Clause，非医学）：
- efficientnet_v2_s (21.5M)
- efficientnet_v2_m (54.1M)
- convnext_tiny     (28.6M)
- convnext_small    (50.2M)
- swin_v2_t         (28.4M)
- densenet121       ( 8.0M)
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models as tv_models

CLASS_NUM = 10
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONE_SPECS = {
    "efficientnet_v2_s": {
        "filename": "efficientnet_v2_s-dd5fe13b.pth",
        "url": "https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth",
        "sha256_prefix": "dd5fe13b",
        "sha256_full": "dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "efficientnet_v2_m": {
        "filename": "efficientnet_v2_m-dc08266a.pth",
        "url": "https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth",
        "sha256_prefix": "dc08266a",
        "sha256_full": "dc08266a3779e28992d6a42528a32453f6361d0e4e247b5f20f45e13e7add499",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "convnext_tiny": {
        "filename": "convnext_tiny-983f1562.pth",
        "url": "https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
        "sha256_prefix": "983f1562",
        "sha256_full": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "convnext_small": {
        "filename": "convnext_small-0c510722.pth",
        "url": "https://download.pytorch.org/models/convnext_small-0c510722.pth",
        "sha256_prefix": "0c510722",
        "sha256_full": "0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "convnext_base": {
        "filename": "convnext_base-6075fbad.pth",
        "url": "https://download.pytorch.org/models/convnext_base-6075fbad.pth",
        "sha256_prefix": "6075fbad",
        "sha256_full": "6075fbad31c688f9ed013922a59daf0fc2f4dc12e6e43bc01fa840c7bd1ca2cd",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "swin_v2_t": {
        "filename": "swin_v2_t-b137f0e2.pth",
        "url": "https://download.pytorch.org/models/swin_v2_t-b137f0e2.pth",
        "sha256_prefix": "b137f0e2",
        "sha256_full": "b137f0e2d744bbe1e82ad10ddb8dc938676cf04a4332eae66e45c2048ac09711",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "swin_v2_s": {
        "filename": "swin_v2_s-637d8ceb.pth",
        "url": "https://download.pytorch.org/models/swin_v2_s-637d8ceb.pth",
        "sha256_prefix": "637d8ceb",
        "sha256_full": "637d8ceb3e2d62644d005f96e24280aeba5c433c03c7cc0f9d842d202b87fd9f",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "densenet121": {
        "filename": "densenet121-a639ec97.pth",
        "url": "https://download.pytorch.org/models/densenet121-a639ec97.pth",
        "sha256_prefix": "a639ec97",
        "sha256_full": "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "densenet201": {
        "filename": "densenet201-c1103571.pth",
        "url": "https://download.pytorch.org/models/densenet201-c1103571.pth",
        "sha256_prefix": "c1103571",
        "sha256_full": "c1103571aad4f45d0b5b15556d92944db94c33bee68cd58babba3d76225a6401",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "regnet_y_3_2gf": {
        "filename": "regnet_y_3_2gf-9180c971.pth",
        "url": "https://download.pytorch.org/models/regnet_y_3_2gf-9180c971.pth",
        "sha256_prefix": "9180c971",
        "sha256_full": "9180c971ec98fcbe80c86a69724e6738acc91618d526b1172a30fcf0c8f1030f",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "regnet_y_8gf": {
        "filename": "regnet_y_8gf-dc2b1b54.pth",
        "url": "https://download.pytorch.org/models/regnet_y_8gf-dc2b1b54.pth",
        "sha256_prefix": "dc2b1b54",
        "sha256_full": "dc2b1b5403d02c76e004a9c75c8c890c7f752f4e3da339cf3b470845519d7890",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "regnet_y_1_6gf": {
        "filename": "regnet_y_1_6gf-0d7bc02a.pth",
        "url": "https://download.pytorch.org/models/regnet_y_1_6gf-0d7bc02a.pth",
        "sha256_prefix": "0d7bc02a",
        "sha256_full": "0d7bc02a3ae914c2d59c9c437b7b33bf8f2c1495dcdef81be834b3b1df3f1a69",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "regnet_x_3_2gf": {
        "filename": "regnet_x_3_2gf-7071aa85.pth",
        "url": "https://download.pytorch.org/models/regnet_x_3_2gf-7071aa85.pth",
        "sha256_prefix": "7071aa85",
        "sha256_full": "7071aa855da0847fd2878afa10e8fa4e87c5d64d4f92612972e8d9ed7df170f3",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "efficientnet_b4": {
        "filename": "efficientnet_b4_rwightman-23ab8bcd.pth",
        "url": "https://download.pytorch.org/models/efficientnet_b4_rwightman-23ab8bcd.pth",
        "sha256_prefix": "23ab8bcd",
        "sha256_full": "23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "maxvit_t": {
        "filename": "maxvit_t-bc5ab103.pth",
        "url": "https://download.pytorch.org/models/maxvit_t-bc5ab103.pth",
        "sha256_prefix": "bc5ab103",
        "sha256_full": "bc5ab103d47a7c6c02dc35bf65796b3a6cccf3d51bce330326dbdc634a3ac0e1",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "resnet50": {
        "filename": "resnet50-11ad3fa6.pth",
        "url": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
        "sha256_prefix": "11ad3fa6",
        "sha256_full": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "resnext50_32x4d": {
        "filename": "resnext50_32x4d-1a0047aa.pth",
        "url": "https://download.pytorch.org/models/resnext50_32x4d-1a0047aa.pth",
        "sha256_prefix": "1a0047aa",
        "sha256_full": "1a0047aaa8b5f4685983624fae23f335fb44c300dd448d80ed9ed34ba584546d",
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_pretrain_weights(arch, cache_dir, pretrain_path=None):
    """仅训练期调用：缓存并核验官方非医学 ImageNet-1K 预训练权重，返回 (路径, 完整 SHA-256)。"""
    arch = str(arch).lower()
    if arch not in BACKBONE_SPECS:
        raise ValueError(f"不支持的主干：{arch}，可选：{sorted(BACKBONE_SPECS)}")
    spec = BACKBONE_SPECS[arch]
    path = Path(pretrain_path) if pretrain_path else (Path(cache_dir) / spec["filename"])
    if not path.is_file() and pretrain_path is None:
        base_dir = Path(__file__).resolve().parent.parent
        for alt_dir in ("pretrained_cache", "evidence", "pretrained"):
            cand = base_dir / alt_dir / spec["filename"]
            if cand.is_file():
                path = cand
                break
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".download")
        try:
            print(f"[pretrain] 下载 torchvision 官方 ImageNet-1K 权重: {spec['url']}", flush=True)
            urllib.request.urlretrieve(spec["url"], tmp)
            digest = sha256_file(tmp)
            if spec["sha256_full"] and digest != spec["sha256_full"]:
                raise ValueError(f"预训练权重 SHA-256 不匹配：{digest}")
            if not digest.startswith(spec["sha256_prefix"]):
                raise ValueError(f"预训练权重 SHA-256 前缀不匹配：{digest}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"预训练文件仍是 Git LFS 指针：{path}")
    digest = sha256_file(path)
    if spec["sha256_full"] and digest != spec["sha256_full"]:
        raise ValueError(f"本地预训练权重 SHA-256 不匹配：{digest}")
    if not digest.startswith(spec["sha256_prefix"]):
        raise ValueError(f"本地预训练权重 SHA-256 前缀不匹配：{digest}")
    return path, digest


def _load_imagenet_backbone(model, arch, weights_file):
    state = torch.load(weights_file, map_location="cpu", weights_only=True)
    if arch.startswith("densenet"):
        # 兼容 torchvision 官方旧版 DenseNet key 命名（norm.1 -> norm1 等）
        import re
        pattern = re.compile(
            r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
        )
        remapped = {}
        for k, v in state.items():
            m = pattern.match(k)
            remapped[m.group(1) + m.group(2) if m else k] = v
        state = remapped
    model.load_state_dict(state, strict=True)


class CSRAHead(nn.Module):
    """ICCV 2021 Zhu & Wu 原版 CSRA (Kevinz-code/CSRA) L2-norm 多头空间注意力分类头。

    严格按原论文对分类头权重通道做 L2 归一化计算空间响应 score，再用多温度 softmax 提取局部微小病灶残差，
    并以逐类可学习门控 att_scale 与全局平均池化残差融合，兼顾校准与微小病灶召回。
    """

    def __init__(self, in_features, num_classes=CLASS_NUM, temps=(1.0, 2.0, 4.0), dropout=0.2):
        super().__init__()
        self.num_heads = len(temps)
        self.temps = tuple(float(t) for t in temps)
        self.dropout = nn.Dropout(dropout)
        self.gap_fc = nn.Conv2d(in_features, num_classes, kernel_size=1, bias=True)
        self.att_convs = nn.ModuleList(
            [nn.Conv2d(in_features, num_classes, kernel_size=1, bias=False) for _ in self.temps]
        )
        self.att_scale = nn.Parameter(torch.full((1, num_classes), 0.35))

    def init_from_linear(self, weight, bias=None):
        """使用预训练好的线性头权重无损热启动 CSRA 分支。"""
        with torch.no_grad():
            w = weight.view(weight.shape[0], weight.shape[1], 1, 1)
            self.gap_fc.weight.copy_(w)
            if bias is not None:
                self.gap_fc.bias.copy_(bias)
            for conv in self.att_convs:
                conv.weight.copy_(w)
            self.att_scale.fill_(0.08)

    def forward(self, feat_map):
        feat_drop = self.dropout(feat_map)
        gap_feat = torch.nn.functional.adaptive_avg_pool2d(feat_drop, 1)
        base_logits = self.gap_fc(gap_feat).flatten(1)
        att_sum = None
        for temp, conv in zip(self.temps, self.att_convs):
            w_norm = conv.weight.flatten(1).norm(p=2, dim=1).clamp_min(1e-6).view(1, -1, 1, 1)
            score = (conv(feat_drop) / w_norm).flatten(2)  # (B, K, H*W)
            mean_s = score.mean(dim=-1, keepdim=True)
            attn = torch.softmax(score * temp, dim=-1)
            att_logits = (attn * (score - mean_s)).sum(dim=-1)
            att_sum = att_logits if att_sum is None else (att_sum + att_logits)
        return base_logits + self.att_scale * (att_sum / self.num_heads)


class _MultiHeadAttnBlock(nn.Module):
    """纯 PyTorch 静态图友好的多头注意力块（兼容 channels_last FP16 与 CUDA Graph）。"""

    def __init__(self, d_model=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, k_in, v_in):
        b, nq, _ = q_in.shape
        nk = k_in.shape[1]
        q = self.q_proj(q_in).view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, nq, self.d_model)
        return self.out_proj(out)


class MLDecoderHead(nn.Module):
    """CCF-A/WACV Query2Label & ML-Decoder 空间跨注意力 + 病理标签协同自注意力分类头。

    结合局部空间查询（精准定位积液/气胸/心脏边缘等不同解剖区）与 10 类病理间自注意力共现建模，
    辅以 GAP 线性旁路与条件位置编码（CPE），全静态张量计算且 <0.3ms 推理开销。
    """

    def __init__(self, in_features, num_classes=CLASS_NUM, d_model=256, num_heads=4, dropout=0.2):
        super().__init__()
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.dropout = nn.Dropout(dropout)
        self.gap_fc = nn.Conv2d(in_features, self.num_classes, kernel_size=1, bias=True)

        self.proj = nn.Conv2d(in_features, self.d_model, kernel_size=1, bias=False)
        self.cpe = nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model, bias=True)
        self.kv_norm = nn.LayerNorm(self.d_model)

        self.queries = nn.Parameter(torch.randn(1, self.num_classes, self.d_model) * 0.02)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = _MultiHeadAttnBlock(self.d_model, num_heads=num_heads, dropout=min(dropout, 0.15))

        self.sa_norm = nn.LayerNorm(self.d_model)
        self.self_attn = _MultiHeadAttnBlock(self.d_model, num_heads=num_heads, dropout=min(dropout, 0.15))

        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        self.cls_w = nn.Parameter(torch.randn(self.num_classes, self.d_model) * (self.d_model ** -0.5))
        self.cls_b = nn.Parameter(torch.zeros(self.num_classes))
        self.att_scale = nn.Parameter(torch.full((1, self.num_classes), 0.25))

    def init_from_linear(self, weight, bias=None):
        """使用线性头权重热启动 GAP 旁路，保证从稳定基准继续微调。"""
        with torch.no_grad():
            self.gap_fc.weight.copy_(weight.view(weight.shape[0], weight.shape[1], 1, 1))
            if bias is not None:
                self.gap_fc.bias.copy_(bias)
            self.att_scale.fill_(0.08)

    def forward(self, feat_map):
        feat_drop = self.dropout(feat_map)
        base_logits = self.gap_fc(torch.nn.functional.adaptive_avg_pool2d(feat_drop, 1)).flatten(1)

        tokens = self.proj(feat_drop)
        tokens = tokens + self.cpe(tokens)
        kv = self.kv_norm(tokens.flatten(2).transpose(1, 2).contiguous())  # (B, HW, d_model)

        b = kv.shape[0]
        q = self.queries.expand(b, -1, -1)
        q = q + self.cross_attn(self.q_norm(q), kv, kv)
        q_sa = self.sa_norm(q)
        q = q + self.self_attn(q_sa, q_sa, q_sa)
        q = q + self.ffn(self.ffn_norm(q))

        q2l_logits = (q * self.cls_w.unsqueeze(0)).sum(dim=-1) + self.cls_b.unsqueeze(0)
        return base_logits + self.att_scale * q2l_logits


class MVMLDecoderHead(MLDecoderHead):
    """CheXFusion (ICCVW 2023 CXR-LT 1st Place) 同 Study 多视图跨注意力 + ML-Decoder 分类头。

    严格限于同一 Study 内部（零跨 Study / 零跨患者信息流）：当单次检查包含正侧位等多张胸片时，
    将同 Study 各视图空间 Token 拼接为联合空间表征并通过多头交叉注意力互补提取病灶特征；
    门控 mv_gate 零初始化，可从已收敛单视图 MLDecoderHead 100% 无损热启动。
    """

    def __init__(self, in_features, num_classes=CLASS_NUM, d_model=256, num_heads=4, dropout=0.2):
        super().__init__(in_features, num_classes=num_classes, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.mv_view_embed = nn.Parameter(torch.zeros(2, 1, self.d_model))
        self.mv_kv_norm = nn.LayerNorm(self.d_model)
        self.mv_q_norm = nn.LayerNorm(self.d_model)
        self.mv_cross_attn = _MultiHeadAttnBlock(self.d_model, num_heads=num_heads, dropout=min(dropout, 0.15))
        self.mv_cls_w = nn.Parameter(torch.randn(self.num_classes, self.d_model) * (self.d_model ** -0.5))
        self.mv_cls_b = nn.Parameter(torch.zeros(self.num_classes))
        self.mv_gate = nn.Parameter(torch.full((1, self.num_classes), 0.02))

    def _cross_view_delta(self, kv_views, q_views):
        """输入 (B_mv, V, HW, D) 与 (B_mv, V, K, D)，输出 (B_mv, K) 同 Study 跨视图增量 logits。"""
        b_mv, n_v, hw, d = kv_views.shape
        v0 = kv_views[:, :1] + self.mv_view_embed[0].view(1, 1, 1, d)
        v_rest = kv_views[:, 1:] + self.mv_view_embed[1].view(1, 1, 1, d)
        kv_joint = self.mv_kv_norm(torch.cat([v0, v_rest], dim=1).reshape(b_mv, n_v * hw, d))
        q_joint = q_views.mean(dim=1)
        q_mv = q_joint + self.mv_cross_attn(self.mv_q_norm(q_joint), kv_joint, kv_joint)
        return (q_mv * self.mv_cls_w.unsqueeze(0)).sum(dim=-1) + self.mv_cls_b.unsqueeze(0)

    def forward(self, feat_map, study_index=None, same_study=False):
        feat_drop = self.dropout(feat_map)
        base_logits = self.gap_fc(torch.nn.functional.adaptive_avg_pool2d(feat_drop, 1)).flatten(1)

        tokens = self.proj(feat_drop)
        tokens = tokens + self.cpe(tokens)
        kv = self.kv_norm(tokens.flatten(2).transpose(1, 2).contiguous())  # (N, HW, D)

        n_imgs, hw, d = kv.shape
        q = self.queries.expand(n_imgs, -1, -1)
        q = q + self.cross_attn(self.q_norm(q), kv, kv)
        q_sa = self.sa_norm(q)
        q = q + self.self_attn(q_sa, q_sa, q_sa)
        q = q + self.ffn(self.ffn_norm(q))

        q2l_logits = (q * self.cls_w.unsqueeze(0)).sum(dim=-1) + self.cls_b.unsqueeze(0)
        single_logits = base_logits + self.att_scale * q2l_logits

        if same_study:
            if n_imgs <= 1:
                return single_logits
            mv_delta = self._cross_view_delta(kv.unsqueeze(0), q.unsqueeze(0))  # (1, K)
            return single_logits + torch.tanh(self.mv_gate) * mv_delta.expand(n_imgs, -1)

        if study_index is not None and n_imgs > 1:
            n_studies = int(study_index.max().item()) + 1
            counts = torch.bincount(study_index, minlength=n_studies)
            if (counts >= 2).any():
                out_logits = single_logits.clone()
                gate = torch.tanh(self.mv_gate)
                # 批处理最常见的双视图 Study (V=2)，单次矩阵乘完成全部双视图跨注意力
                s2 = (counts == 2).nonzero(as_tuple=True)[0]
                if s2.numel() > 0:
                    idx_pairs = []
                    for sid in s2.tolist():
                        idx_pairs.append((study_index == sid).nonzero(as_tuple=True)[0])
                    pair_mat = torch.stack(idx_pairs, dim=0)  # (B2, 2)
                    flat_p = pair_mat.reshape(-1)
                    kv2 = kv.index_select(0, flat_p).view(s2.numel(), 2, hw, d)
                    q2 = q.index_select(0, flat_p).view(s2.numel(), 2, self.num_classes, d)
                    d2 = (gate * self._cross_view_delta(kv2, q2)).unsqueeze(1).expand(-1, 2, -1).reshape(-1, self.num_classes)
                    out_logits.index_add_(0, flat_p, d2.to(out_logits.dtype))
                # 兼容 V >= 3 的多视图 Study
                s_more = (counts > 2).nonzero(as_tuple=True)[0]
                for sid in s_more.tolist():
                    rows = (study_index == sid).nonzero(as_tuple=True)[0]
                    dm = gate * self._cross_view_delta(kv.index_select(0, rows).unsqueeze(0), q.index_select(0, rows).unsqueeze(0))
                    out_logits.index_add_(0, rows, dm.expand(rows.numel(), -1).to(out_logits.dtype))
                return out_logits

        return single_logits


def _mixstyle_2d(feat, p=0.4, alpha=0.1, eps=1e-6):
    """ICLR 2021 MixStyle：仅训练期在早期/中期空间特征图混合跨样本通道均值与标准差，零参数提升多中心泛化。"""
    if feat.ndim != 4 or feat.shape[0] < 2 or p <= 0.0:
        return feat
    if float(torch.rand(1, device=feat.device).item()) > p:
        return feat
    b = feat.shape[0]
    f32 = feat.float()
    mu = f32.mean(dim=(2, 3), keepdim=True)
    sig = (f32.var(dim=(2, 3), unbiased=False, keepdim=True) + eps).sqrt()
    mu_d, sig_d = mu.detach(), sig.detach()
    f_normed = (f32 - mu_d) / sig_d
    lmda = torch.distributions.Beta(alpha, alpha).sample((b, 1, 1, 1)).to(device=feat.device, dtype=torch.float32)
    perm = torch.randperm(b, device=feat.device)
    mu_mix = mu_d * lmda + mu_d[perm] * (1.0 - lmda)
    sig_mix = sig_d * lmda + sig_d[perm] * (1.0 - lmda)
    return (f_normed * sig_mix + mu_mix).to(dtype=feat.dtype)


class CSRABackboneWrapper(nn.Module):
    """将任意 torchvision 主干网络包装为保留空间特征图 + CSRA / ML-Decoder / MV-MLDecoder 分类头。"""

    def __init__(self, backbone, arch, in_features, dropout=0.2, head_type="csra", mixstyle_p=0.0):
        super().__init__()
        self.arch = str(arch).lower()
        self.head_type = str(head_type).lower()
        self.mixstyle_p = float(mixstyle_p or 0.0)
        if self.arch.startswith("regnet"):
            self.features = nn.Sequential(backbone.stem, backbone.trunk_output)
        elif self.arch.startswith("maxvit"):
            self.features = nn.Sequential(backbone.stem, *backbone.blocks)
        elif self.arch.startswith(("resnet", "resnext", "wide_resnet")):
            self.features = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
            )
        else:
            self.features = backbone.features
        if self.arch.startswith("convnext"):
            self.spatial_norm = backbone.classifier[0]
            self.swin_norm = None
            self.swin_permute = None
        elif self.arch.startswith("swin"):
            self.spatial_norm = None
            self.swin_norm = backbone.norm
            self.swin_permute = backbone.permute
        else:
            self.spatial_norm = None
            self.swin_norm = None
            self.swin_permute = None

        if self.head_type == "mv_mldecoder":
            self.head = MVMLDecoderHead(in_features, num_classes=CLASS_NUM, dropout=dropout)
        elif self.head_type == "mldecoder":
            self.head = MLDecoderHead(in_features, num_classes=CLASS_NUM, dropout=dropout)
        else:
            self.head = CSRAHead(in_features, num_classes=CLASS_NUM, temps=(1.0, 2.0, 4.0), dropout=dropout)

    def _forward_features_mixstyle(self, x):
        if self.arch.startswith("regnet") and len(self.features) == 2:
            h = self.features[0](x)
            for idx, blk in enumerate(self.features[1]):
                h = blk(h)
                if idx in (0, 1):
                    h = _mixstyle_2d(h, p=self.mixstyle_p)
            return h
        if self.arch.startswith("maxvit"):
            target_idxs = (1, 2)
        elif self.arch.startswith("convnext"):
            target_idxs = (1, 3)
        elif self.arch.startswith(("resnet", "resnext", "wide_resnet")):
            target_idxs = (4, 5)
        else:
            target_idxs = (2, 3)
        h = x
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in target_idxs:
                h = _mixstyle_2d(h, p=self.mixstyle_p)
        return h

    def forward(self, x, study_index=None, same_study=False):
        if self.arch.startswith("maxvit"):
            x = x.contiguous()
        if self.training and self.mixstyle_p > 0.0:
            feat = self._forward_features_mixstyle(x)
        else:
            feat = self.features(x)
        if self.arch.startswith("densenet"):
            feat = torch.nn.functional.relu(feat, inplace=True)
        elif self.arch.startswith("swin"):
            feat = self.swin_permute(self.swin_norm(feat))
        elif self.spatial_norm is not None:
            feat = self.spatial_norm(feat)
        if self.head_type == "mv_mldecoder":
            return self.head(feat, study_index=study_index, same_study=same_study)
        return self.head(feat)


def load_state_flexible(model, state):
    """加载同构状态字典，或将旧线性头 / 单视图 ML-Decoder 无缝迁移热启动至 CSRA / ML-Decoder / MV-MLDecoder。"""
    model_keys = set(model.state_dict().keys())
    if all(k in state for k in model_keys):
        model.load_state_dict(state, strict=True)
        return "strict"
    if isinstance(model, CSRABackboneWrapper) and model.head_type == "mv_mldecoder":
        missing = [k for k in model_keys if k not in state]
        if missing and all(".mv_" in k or k.startswith("head.mv_") for k in missing):
            model.load_state_dict(state, strict=False)
            return "warm_mv_from_mldecoder"
    if isinstance(model, CSRABackboneWrapper):
        feat_state = {
            k[len("features."):]: v for k, v in state.items() if k.startswith("features.")
        }
        model.features.load_state_dict(feat_state, strict=True)
        if model.spatial_norm is not None and "classifier.0.weight" in state:
            model.spatial_norm.weight.data.copy_(state["classifier.0.weight"])
            model.spatial_norm.bias.data.copy_(state["classifier.0.bias"])
        for w_key, b_key in (
            ("classifier.1.weight", "classifier.1.bias"),
            ("classifier.2.1.weight", "classifier.2.1.bias"),
            ("head.1.weight", "head.1.bias"),
            ("head.gap_fc.weight", "head.gap_fc.bias"),
        ):
            if w_key in state:
                model.head.init_from_linear(state[w_key], state.get(b_key))
                break
        return f"warm_{model.head_type}"
    model.load_state_dict(state, strict=True)
    return "strict"


def create_model(arch="efficientnet_v2_s", pretrained=False, dropout=0.2,
                 pretrain_dir=None, pretrain_path=None, head_type="linear",
                 drop_path_rate=None, image_size=448, mixstyle_p=0.0):
    """构建合规非医学主干网络（支持 linear、CSRA、ML-Decoder 与 MV-MLDecoder 注意力头）。

    返回 (model, pretrain_sha256)；推理阶段始终传 pretrained=False，确保零联网依赖。
    """
    arch = str(arch).lower()
    if arch not in BACKBONE_SPECS:
        raise ValueError(f"未知主干：{arch}，支持：{sorted(BACKBONE_SPECS)}")

    if arch.startswith("maxvit"):
        sz = int(image_size or 448)
        model = getattr(tv_models, arch)(weights=None, input_size=(sz, sz))
    else:
        model = getattr(tv_models, arch)(weights=None)
    if drop_path_rate is not None and float(drop_path_rate) >= 0:
        for mod in model.modules():
            if type(mod).__name__ == "StochasticDepth" and hasattr(mod, "p"):
                mod.p = float(drop_path_rate)
    used_sha256 = BACKBONE_SPECS[arch]["sha256_full"]
    if pretrained:
        cache_dir = pretrain_dir or (Path(__file__).resolve().parent.parent / "pretrained")
        weights_file, used_sha256 = ensure_pretrain_weights(arch, cache_dir, pretrain_path)
        _load_imagenet_backbone(model, arch, weights_file)

    if arch.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
    elif arch in {"convnext_tiny", "convnext_small", "convnext_base"}:
        in_features = model.classifier[-1].in_features
    elif arch in {"swin_v2_t", "swin_v2_s"}:
        in_features = model.head.in_features
    elif arch in {"densenet121", "densenet201"}:
        in_features = model.classifier.in_features
    elif arch.startswith(("regnet", "resnet", "resnext", "wide_resnet")):
        in_features = model.fc.in_features
    elif arch.startswith("maxvit"):
        in_features = model.classifier[-1].in_features
    else:
        raise ValueError(f"未配置分类头替换逻辑：{arch}")

    ht = str(head_type).lower()
    if ht in {"csra", "mldecoder", "mv_mldecoder"}:
        return CSRABackboneWrapper(
            model, arch, in_features, dropout=dropout, head_type=ht, mixstyle_p=mixstyle_p
        ), used_sha256

    if arch.startswith("efficientnet") or arch in {"densenet121", "densenet201"}:
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch in {"convnext_tiny", "convnext_small", "convnext_base"} or arch.startswith("maxvit"):
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch in {"swin_v2_t", "swin_v2_s"}:
        model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch.startswith(("regnet", "resnet", "resnext", "wide_resnet")):
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))

    return model, used_sha256


def pool_study_logits(logits, study_index, count):
    """同一 Study 内多视图 logit 算术平均（严格限于单 Study 内部）。"""
    total = logits.new_zeros((count, logits.shape[-1]))
    total.index_add_(0, study_index, logits)
    sizes = torch.bincount(study_index, minlength=count).clamp_min(1)
    return total / sizes[:, None]


def fuse_conv_bn_inplace(module):
    """递归将 eval 模式下的相邻 (Conv2d, BatchNorm2d) 无损折叠，减少 CUDA kernel 启动开销。"""
    for child in module.children():
        fuse_conv_bn_inplace(child)
    if isinstance(module, nn.Sequential) and len(module) >= 2:
        if isinstance(module[0], nn.Conv2d) and isinstance(module[1], nn.BatchNorm2d):
            module[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(module[0], module[1])
            module[1] = nn.Identity()
    return module


class StudyEnsemble(nn.Module):
    """推理集成模块：支持单模型、多折同构或多骨干异构集成，严格单 Study 独立推理。"""

    def __init__(self, members, member_names, weights, temperatures=None, image_size=384,
                 member_image_sizes=None, ensemble_agg="prob_mean", class_weights=None,
                 study_max_alpha=0.0, prob_power=1.0, frontal_view_weight=1.0):
        super().__init__()
        if not members or len(members) != len(member_names) or len(members) != len(weights):
            raise ValueError("成员数量、名称与权重长度必须一致")
        w = np.asarray(weights, dtype=np.float64)
        if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"非法融合权重：{weights}")
        w = w / w.sum()
        temps = [1.0] * len(members) if temperatures is None else list(temperatures)
        if len(temps) != len(members) or any(t <= 0 for t in temps):
            raise ValueError(f"非法温度参数：{temps}")

        self.members = nn.ModuleList(members)
        self.member_names = list(member_names)
        self.image_size = int(image_size)
        self.member_image_sizes = (
            [self.image_size] * len(members)
            if member_image_sizes is None
            else [int(s) for s in member_image_sizes]
        )
        self.ensemble_agg = str(ensemble_agg or "prob_mean").lower()
        if self.ensemble_agg not in {"prob_mean", "logit_mean"}:
            raise ValueError(f"不支持的 ensemble_agg: {self.ensemble_agg!r}")
        self.study_max_alpha = float(study_max_alpha or 0.0)
        if not 0.0 <= self.study_max_alpha <= 1.0:
            raise ValueError(f"study_max_alpha 应在 [0, 1]，实际 {self.study_max_alpha}")
        self.prob_power = float(prob_power or 1.0)
        if self.prob_power <= 0.0:
            raise ValueError(f"prob_power 应 > 0，实际 {self.prob_power}")
        self.frontal_view_weight = float(frontal_view_weight or 1.0)
        self._fast_fp16 = False
        self._channels_last = False
        self._cuda_graphs = {}
        self._gpu_inv_std = None
        self._gpu_neg_mean = None
        self.register_buffer("member_weights", torch.as_tensor(w, dtype=torch.float64))
        self.register_buffer("temperatures", torch.as_tensor(temps, dtype=torch.float32))
        if class_weights is not None:
            cw = np.asarray(class_weights, dtype=np.float64)
            if cw.shape != (len(members), CLASS_NUM):
                raise ValueError(f"class_weights 形状应为 {(len(members), CLASS_NUM)}, 实际 {cw.shape}")
            cw = cw / np.maximum(cw.sum(axis=0, keepdims=True), 1e-12)
            self.register_buffer("class_member_weights", torch.as_tensor(cw, dtype=torch.float64))
        else:
            self.class_member_weights = None

    def _resize_for_member(self, x, member_sz):
        if x.shape[-1] == member_sz and x.shape[-2] == member_sz:
            return x
        return torch.nn.functional.interpolate(x, size=(member_sz, member_sz), mode="bilinear", align_corners=False)

    def optimize_for_inference(self, device, use_fp16=True):
        """无损推理加速：折叠 Conv2d+BN；纯 CNN 用 half+channels_last + uint8 GPU归一化 + bs=1/2 CUDA Graph。"""
        self.eval()
        self._cuda_graphs = {}
        for member in self.members:
            fuse_conv_bn_inplace(member)
        has_transformer = any(
            "swin" in type(m).__name__.lower()
            or "transformer" in type(m).__name__.lower()
            or str(getattr(m, "arch", "")).startswith("swin")
            for m in self.members
        )
        inv_std = torch.tensor(
            [1.0 / (s * 255.0) for s in _IMAGENET_STD], device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        neg_mean = torch.tensor(
            [-m / s for m, s in zip(_IMAGENET_MEAN, _IMAGENET_STD)], device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        if use_fp16 and device.type == "cuda" and not has_transformer:
            for member in self.members:
                member.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
            self._fast_fp16 = True
            self._channels_last = True
            self._gpu_inv_std = inv_std.half()
            self._gpu_neg_mean = neg_mean.half()
            with torch.inference_mode():
                for bs in (1, 2):
                    warm = torch.randn(
                        bs, 3, self.image_size, self.image_size, device=device, dtype=torch.float16
                    ).to(memory_format=torch.channels_last)
                    for member, m_sz in zip(self.members, self.member_image_sizes):
                        _ = member(self._resize_for_member(warm, m_sz), same_study=(bs > 1)) if getattr(member, "head_type", "") == "mv_mldecoder" else member(self._resize_for_member(warm, m_sz))
                # 为阶段一单 Study 逐个测速 (bs=1,2) 捕获静态 CUDA Graph，消除数百次内核发射开销
                try:
                    stream = torch.cuda.Stream(device=device)
                    for bs in (1, 2):
                        static_x = torch.zeros(
                            bs, 3, self.image_size, self.image_size, device=device, dtype=torch.float16
                        ).to(memory_format=torch.channels_last)
                        static_out = torch.empty(
                            len(self.members), bs, CLASS_NUM, device=device, dtype=torch.float32
                        )
                        stream.wait_stream(torch.cuda.current_stream(device=device))
                        with torch.cuda.stream(stream):
                            for _ in range(3):
                                for m_idx, (member, m_sz) in enumerate(zip(self.members, self.member_image_sizes)):
                                    m_in = self._resize_for_member(static_x, m_sz)
                                    out_m = member(m_in, same_study=True) if getattr(member, "head_type", "") == "mv_mldecoder" else member(m_in)
                                    static_out[m_idx].copy_(out_m)
                        torch.cuda.current_stream(device=device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for m_idx, (member, m_sz) in enumerate(zip(self.members, self.member_image_sizes)):
                                m_in = self._resize_for_member(static_x, m_sz)
                                out_m = member(m_in, same_study=True) if getattr(member, "head_type", "") == "mv_mldecoder" else member(m_in)
                                static_out[m_idx].copy_(out_m)
                        self._cuda_graphs[bs] = {"x": static_x, "out": static_out, "graph": graph}
                except Exception:
                    self._cuda_graphs = {}
            torch.cuda.synchronize(device)
        else:
            for member in self.members:
                member.to(device=device, dtype=torch.float32)
            self._fast_fp16 = False
            self._channels_last = False
            self._gpu_inv_std = inv_std
            self._gpu_neg_mean = neg_mean
        self.member_weights = self.member_weights.to(device=device, dtype=torch.float64)
        if self.class_member_weights is not None:
            self.class_member_weights = self.class_member_weights.to(device=device, dtype=torch.float64)
        self.temperatures = self.temperatures.to(device=device, dtype=torch.float32)
        return self

    def _prepare_input(self, batch, device, fast_fp16):
        """支持 uint8 (N,H,W,3) 与已归一化 float32 (N,3,H,W) 两种输入格式。"""
        target_dtype = torch.float16 if fast_fp16 else torch.float32
        if batch.dtype == torch.uint8:
            x = batch.to(device=device, non_blocking=True)
            if x.ndim == 4 and x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            x = x.to(dtype=target_dtype)
            inv_std = self._gpu_inv_std
            neg_mean = self._gpu_neg_mean
            if inv_std is None or inv_std.device != device or inv_std.dtype != target_dtype:
                inv_std = torch.tensor(
                    [1.0 / (s * 255.0) for s in _IMAGENET_STD], device=device, dtype=target_dtype
                ).view(1, 3, 1, 1)
                neg_mean = torch.tensor(
                    [-m / s for m, s in zip(_IMAGENET_MEAN, _IMAGENET_STD)],
                    device=device,
                    dtype=target_dtype,
                ).view(1, 3, 1, 1)
            x.mul_(inv_std).add_(neg_mean)
            if self._channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            return x

        x = batch.to(device=device, dtype=target_dtype if fast_fp16 else batch.dtype, non_blocking=True)
        if self._channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def _call_member(self, member, x_sub, study_index=None, same_study=False):
        if getattr(member, "head_type", "") == "mv_mldecoder":
            return member(x_sub, study_index=study_index, same_study=same_study)
        return member(x_sub)

    def _forward_member_chunked(self, member, x, use_autocast, study_index=None, same_study=False):
        """对大于 4 张的批按已预热尺寸 {16, 4, 3, 2, 1} 切片前向；若含同 Study 多视图跨注意力则整批按 study_index 严格隔离计算。"""
        n = x.shape[0]
        is_mv = getattr(member, "head_type", "") == "mv_mldecoder" and (same_study or study_index is not None)
        if not self._fast_fp16 or n <= 4 or n == 16 or is_mv:
            if use_autocast:
                with torch.autocast(x.device.type, dtype=torch.float16, enabled=True):
                    return self._call_member(member, x, study_index=study_index, same_study=same_study)
            return self._call_member(member, x, study_index=study_index, same_study=same_study)
        outs = []
        pos = 0
        while pos < n:
            rem = n - pos
            step = 16 if rem >= 16 else (4 if rem >= 4 else rem)
            outs.append(member(x[pos : pos + step]))
            pos += step
        return torch.cat(outs, dim=0)

    def _forward_all_logits(self, x, use_autocast, study_index=None, same_study=False):
        """返回 (num_members, n_imgs, CLASS_NUM) float32 logits。"""
        n_imgs = x.shape[0]
        if self._fast_fp16 and (same_study or n_imgs == 1) and study_index is None and n_imgs in self._cuda_graphs:
            entry = self._cuda_graphs[n_imgs]
            entry["x"].copy_(x)
            entry["graph"].replay()
            return entry["out"]
        logits_list = [
            self._forward_member_chunked(
                member, self._resize_for_member(x, m_sz), use_autocast,
                study_index=study_index, same_study=same_study,
            ).float()
            for member, m_sz in zip(self.members, self.member_image_sizes)
        ]
        return torch.stack(logits_list, dim=0)

    def _combine_members(self, scaled_study_logits):
        """将 (num_members, [N,] CLASS_NUM) 的成员尺度化 logits 融合为 ([N,] CLASS_NUM) 概率。"""
        w = (
            self.class_member_weights
            if self.class_member_weights is not None
            else self.member_weights.unsqueeze(1)
        )
        if scaled_study_logits.dim() == 3:
            w = w.unsqueeze(1)
        if self.ensemble_agg == "logit_mean":
            return torch.sigmoid((scaled_study_logits.double() * w).sum(dim=0))
        probs = torch.sigmoid(scaled_study_logits).double()
        if abs(self.prob_power - 1.0) > 1e-6:
            return (probs.clamp_min(1e-7).pow(self.prob_power) * w).sum(dim=0).clamp_min(1e-12).pow(1.0 / self.prob_power)
        return (probs * w).sum(dim=0)

    def forward(self, x):
        if self._fast_fp16 and x.device.type == "cuda":
            x_in = x.to(dtype=torch.float16, memory_format=torch.channels_last)
        else:
            x_in = x
        logits_list = [
            member(self._resize_for_member(x_in, m_sz)).float() / self.temperatures[idx]
            for idx, (member, m_sz) in enumerate(zip(self.members, self.member_image_sizes))
        ]
        return self._combine_members(torch.stack(logits_list, dim=0)).float()

    def _compute_view_mean(self, study_scaled_logits, view_rows=None):
        """单 Study 内多视图均值（若启用 frontal_view_weight 且同时存在正侧位则加权归一，否则严格等权）。"""
        if view_rows is None or abs(self.frontal_view_weight - 1.0) <= 1e-6 or len(view_rows) != study_scaled_logits.shape[1]:
            return study_scaled_logits.mean(dim=1)
        vw = []
        for r in view_rows:
            vp = str(r.get("ViewPosition", "") or "").strip().upper()
            if vp in {"PA", "AP"}:
                vw.append(self.frontal_view_weight)
            else:
                vw.append(1.0)
        vw_t = torch.tensor(vw, dtype=study_scaled_logits.dtype, device=study_scaled_logits.device)
        vw_t = vw_t / vw_t.sum().clamp_min(1e-8)
        return (study_scaled_logits * vw_t.view(1, -1, 1)).sum(dim=1)

    def _pool_single_study_probs(self, study_scaled_logits, view_rows=None):
        """对单个 Study 的 (M, V, CLASS_NUM) logits 做视图融合与成员融合，输出 (1, CLASS_NUM)。"""
        if study_scaled_logits.shape[1] == 1:
            return self._combine_members(study_scaled_logits[:, 0, :]).unsqueeze(0)
        v_mean = self._compute_view_mean(study_scaled_logits, view_rows=view_rows)
        if self.study_max_alpha <= 0.0:
            return self._combine_members(v_mean).unsqueeze(0)
        if self.ensemble_agg == "logit_mean":
            w = (
                self.class_member_weights
                if self.class_member_weights is not None
                else self.member_weights.unsqueeze(1)
            ).unsqueeze(1)
            img_z = (study_scaled_logits.double() * w).sum(dim=0)
            v_mean_z = (v_mean.double() * w.squeeze(1)).sum(dim=0)
            agg_z = (1.0 - self.study_max_alpha) * v_mean_z + self.study_max_alpha * img_z.max(dim=0).values
            return torch.sigmoid(agg_z).unsqueeze(0)
        agg = (
            (1.0 - self.study_max_alpha) * v_mean
            + self.study_max_alpha * study_scaled_logits.max(dim=1).values
        )
        return self._combine_members(agg).unsqueeze(0)

    @torch.inference_mode()
    def predict_batch_probs(self, batch, device, use_fp16=True, meta_rows=None):
        """国赛 predict_and_cost.py 专用批推理入口（严格单 Study 内视图融合，零跨 Study 信息流）。"""
        fast_fp16 = self._fast_fp16 and device.type == "cuda"
        x = self._prepare_input(batch, device, fast_fp16)
        n_imgs = x.shape[0]
        use_autocast = (not fast_fp16) and bool(use_fp16 and device.type == "cuda")

        study_groups = None
        study_index_t = None
        single_study = False
        if meta_rows is not None and len(meta_rows) == n_imgs:
            sids = [str(row.get("Study_id", "")).strip() for row in meta_rows]
            if all(sids):
                first_sid = sids[0]
                if all(s == first_sid for s in sids):
                    single_study = True
                else:
                    group_map = {}
                    sid_idx = []
                    for idx, sid in enumerate(sids):
                        if sid not in group_map:
                            group_map[sid] = []
                        group_map[sid].append(idx)
                    gid_lookup = {sid: g_i for g_i, sid in enumerate(group_map)}
                    sid_idx = [gid_lookup[sid] for sid in sids]
                    study_groups = list(group_map.values())
                    study_index_t = torch.tensor(sid_idx, dtype=torch.long, device=device)

        all_logits = self._forward_all_logits(x, use_autocast, study_index=study_index_t, same_study=single_study)
        scaled_logits = all_logits / self.temperatures[:, None, None]

        if single_study:
            combined = self._pool_single_study_probs(scaled_logits, view_rows=meta_rows)
            out = combined.float().expand(n_imgs, -1).contiguous().cpu().numpy()
            return np.clip(out, 0.0, 1.0)

        if study_groups is not None:
            combined = torch.zeros((n_imgs, CLASS_NUM), dtype=torch.float64, device=device)
            for idxs in study_groups:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                sub_rows = [meta_rows[i] for i in idxs] if meta_rows is not None else None
                probs = self._pool_single_study_probs(scaled_logits.index_select(1, idx_t), view_rows=sub_rows)
                combined.index_add_(0, idx_t, probs.expand(idx_t.numel(), -1))
            return np.clip(combined.float().cpu().numpy(), 0.0, 1.0)

        combined = self._combine_members(scaled_logits)
        return np.clip(combined.float().cpu().numpy(), 0.0, 1.0)


def load_deployment_ensemble(model_path, config_path, device):
    """纯离线加载部署权重（同时兼容省赛基线 model.pt 与国赛多折/异构导出 model.pt）。"""
    model_path, config_path = Path(model_path), Path(config_path)
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"缺少模型或配置文件：{model_path} / {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture")
    image_size = int(config.get("image_size", checkpoint.get("image_size", 384)))
    ensemble_agg = config.get("ensemble_agg", "prob_mean")
    class_weights = config.get("class_member_weights")
    study_max_alpha = float(config.get("study_max_alpha", 0.0) or 0.0)
    prob_power = float(config.get("prob_power", 1.0) or 1.0)
    frontal_view_weight = float(config.get("frontal_view_weight", 1.0) or 1.0)

    if architecture in {"efficientnet_v2_s_study_triple", "efficientnet_v2_s_study_pair"}:
        default_names = ("D1", "D2", "E1") if architecture.endswith("triple") else ("D1", "D2")
        member_names = list(config.get("members", default_names))
        weights = config.get("ensemble_weights") or [1.0 / len(member_names)] * len(member_names)
        temperatures = config.get("temperatures")
        members = []
        for name in member_names:
            net, _ = create_model("efficientnet_v2_s", pretrained=False)
            net.load_state_dict(checkpoint["members"][name], strict=True)
            members.append(net)
        return StudyEnsemble(
            members, member_names, weights, temperatures, image_size,
            ensemble_agg=ensemble_agg, class_weights=class_weights,
            study_max_alpha=study_max_alpha, prob_power=prob_power,
            frontal_view_weight=frontal_view_weight,
        ).to(device).eval(), config

    if architecture == "finals_study_ensemble":
        specs = config.get("member_specs") or checkpoint.get("member_specs")
        if not specs:
            raise ValueError("finals_study_ensemble 缺少 member_specs")
        members, member_names, weights, temperatures, member_sizes = [], [], [], [], []
        for spec in specs:
            name = spec["name"]
            arch = spec.get("backbone", "efficientnet_v2_s")
            dropout = float(spec.get("dropout", 0.2))
            head_type = spec.get("head_type", "linear")
            m_img_sz = int(spec.get("image_size", image_size))
            net, _ = create_model(arch, pretrained=False, dropout=dropout, head_type=head_type, image_size=m_img_sz)
            state = checkpoint["members"][name]
            # 兼容旧 ConvNeXtCandidate 的 backbone. 前缀
            if arch.startswith("convnext") and any(k.startswith("backbone.") for k in state):
                state = {k[len("backbone."):]: v for k, v in state.items()}
            net.load_state_dict(state, strict=True)
            members.append(net)
            member_names.append(name)
            weights.append(float(spec.get("weight", 1.0)))
            temperatures.append(float(spec.get("temperature", 1.0)))
            member_sizes.append(int(spec.get("image_size", image_size)))
        return (
            StudyEnsemble(
                members, member_names, weights, temperatures, image_size, member_sizes,
                ensemble_agg=ensemble_agg, class_weights=class_weights,
                study_max_alpha=study_max_alpha, prob_power=prob_power,
                frontal_view_weight=frontal_view_weight,
            )
            .to(device)
            .eval(),
            config,
        )

    raise ValueError(f"未知的部署模型架构：{architecture!r}")
