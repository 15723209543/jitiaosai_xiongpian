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
        "sha256_full": None,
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
        "sha256_full": None,
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "swin_v2_t": {
        "filename": "swin_v2_t-b137f0e2.pth",
        "url": "https://download.pytorch.org/models/swin_v2_t-b137f0e2.pth",
        "sha256_prefix": "b137f0e2",
        "sha256_full": None,
        "license": "BSD-3-Clause",
        "dataset": "ImageNet-1K (non-medical)",
    },
    "densenet121": {
        "filename": "densenet121-a639ec97.pth",
        "url": "https://download.pytorch.org/models/densenet121-a639ec97.pth",
        "sha256_prefix": "a639ec97",
        "sha256_full": None,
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
        ev_alt = Path(__file__).resolve().parent.parent / "evidence" / spec["filename"]
        if ev_alt.is_file():
            path = ev_alt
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
    if arch == "densenet121":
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


class CSRABackboneWrapper(nn.Module):
    """将任意 torchvision 主干网络包装为保留空间特征图 + CSRA 空间注意力分类头。"""

    def __init__(self, backbone, arch, in_features, dropout=0.2):
        super().__init__()
        self.arch = str(arch).lower()
        self.features = backbone.features
        if self.arch.startswith("convnext"):
            self.spatial_norm = backbone.classifier[0]
            self.swin_norm = None
            self.swin_permute = None
        elif self.arch == "swin_v2_t":
            self.spatial_norm = None
            self.swin_norm = backbone.norm
            self.swin_permute = backbone.permute
        else:
            self.spatial_norm = None
            self.swin_norm = None
            self.swin_permute = None
        self.head = CSRAHead(in_features, num_classes=CLASS_NUM, temps=(1.0, 2.0, 4.0), dropout=dropout)

    def forward(self, x):
        feat = self.features(x)
        if self.arch == "densenet121":
            feat = torch.nn.functional.relu(feat, inplace=True)
        elif self.arch == "swin_v2_t":
            feat = self.swin_permute(self.swin_norm(feat))
        elif self.spatial_norm is not None:
            feat = self.spatial_norm(feat)
        return self.head(feat)


def load_state_flexible(model, state):
    """加载同构状态字典，或将旧线性头 checkpoint 无缝迁移热启动至 CSRAHead 模型。"""
    model_keys = set(model.state_dict().keys())
    if all(k in state for k in model_keys):
        model.load_state_dict(state, strict=True)
        return "strict"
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
        ):
            if w_key in state:
                model.head.init_from_linear(state[w_key], state.get(b_key))
                break
        return "warm_csra"
    model.load_state_dict(state, strict=True)
    return "strict"


def create_model(arch="efficientnet_v2_s", pretrained=False, dropout=0.2,
                 pretrain_dir=None, pretrain_path=None, head_type="linear"):
    """构建合规非医学主干网络（支持 linear 与 CSRA 空间注意力头）。

    返回 (model, pretrain_sha256)；推理阶段始终传 pretrained=False，确保零联网依赖。
    """
    arch = str(arch).lower()
    if arch not in BACKBONE_SPECS:
        raise ValueError(f"未知主干：{arch}，支持：{sorted(BACKBONE_SPECS)}")

    model = getattr(tv_models, arch)(weights=None)
    used_sha256 = BACKBONE_SPECS[arch]["sha256_full"]
    if pretrained:
        cache_dir = pretrain_dir or (Path(__file__).resolve().parent.parent / "pretrained")
        weights_file, used_sha256 = ensure_pretrain_weights(arch, cache_dir, pretrain_path)
        _load_imagenet_backbone(model, arch, weights_file)

    if arch in {"efficientnet_v2_s", "efficientnet_v2_m"}:
        in_features = model.classifier[-1].in_features
    elif arch in {"convnext_tiny", "convnext_small"}:
        in_features = model.classifier[-1].in_features
    elif arch == "swin_v2_t":
        in_features = model.head.in_features
    elif arch == "densenet121":
        in_features = model.classifier.in_features
    else:
        raise ValueError(f"未配置分类头替换逻辑：{arch}")

    if str(head_type).lower() == "csra":
        return CSRABackboneWrapper(model, arch, in_features, dropout=dropout), used_sha256

    if arch in {"efficientnet_v2_s", "efficientnet_v2_m", "densenet121"}:
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch in {"convnext_tiny", "convnext_small"}:
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch == "swin_v2_t":
        model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))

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
                 study_max_alpha=0.0):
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
            or getattr(m, "arch", "") == "swin_v2_t"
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
                for bs in (1, 2, 3, 4, 16):
                    warm = torch.randn(
                        bs, 3, self.image_size, self.image_size, device=device, dtype=torch.float16
                    ).to(memory_format=torch.channels_last)
                    for member, m_sz in zip(self.members, self.member_image_sizes):
                        _ = member(self._resize_for_member(warm, m_sz))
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
                                    static_out[m_idx].copy_(member(self._resize_for_member(static_x, m_sz)))
                        torch.cuda.current_stream(device=device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for m_idx, (member, m_sz) in enumerate(zip(self.members, self.member_image_sizes)):
                                static_out[m_idx].copy_(member(self._resize_for_member(static_x, m_sz)))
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

    def _forward_member_chunked(self, member, x, use_autocast):
        """对大于 4 张的批按已预热尺寸 {16, 4, 3, 2, 1} 切片前向，防止 cuDNN 对阶段二新 batch 重编译。"""
        n = x.shape[0]
        if not self._fast_fp16 or n <= 4 or n == 16:
            if use_autocast:
                with torch.autocast(x.device.type, dtype=torch.float16, enabled=True):
                    return member(x)
            return member(x)
        outs = []
        pos = 0
        while pos < n:
            rem = n - pos
            step = 16 if rem >= 16 else (4 if rem >= 4 else rem)
            outs.append(member(x[pos : pos + step]))
            pos += step
        return torch.cat(outs, dim=0)

    def _forward_all_logits(self, x, use_autocast):
        """返回 (num_members, n_imgs, CLASS_NUM) float32 logits。"""
        n_imgs = x.shape[0]
        if self._fast_fp16 and n_imgs in self._cuda_graphs:
            entry = self._cuda_graphs[n_imgs]
            entry["x"].copy_(x)
            entry["graph"].replay()
            return entry["out"]
        logits_list = [
            self._forward_member_chunked(member, self._resize_for_member(x, m_sz), use_autocast).float()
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
        return (torch.sigmoid(scaled_study_logits).double() * w).sum(dim=0)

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

    def _pool_single_study_probs(self, study_scaled_logits):
        """对单个 Study 的 (M, V, CLASS_NUM) logits 做视图融合与成员融合，输出 (1, CLASS_NUM)。"""
        if study_scaled_logits.shape[1] == 1:
            return self._combine_members(study_scaled_logits[:, 0, :]).unsqueeze(0)
        if self.study_max_alpha <= 0.0:
            return self._combine_members(study_scaled_logits.mean(dim=1)).unsqueeze(0)
        if self.ensemble_agg == "logit_mean":
            w = (
                self.class_member_weights
                if self.class_member_weights is not None
                else self.member_weights.unsqueeze(1)
            ).unsqueeze(1)
            img_z = (study_scaled_logits.double() * w).sum(dim=0)
            agg_z = (1.0 - self.study_max_alpha) * img_z.mean(dim=0) + self.study_max_alpha * img_z.max(dim=0).values
            return torch.sigmoid(agg_z).unsqueeze(0)
        agg = (
            (1.0 - self.study_max_alpha) * study_scaled_logits.mean(dim=1)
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

        all_logits = self._forward_all_logits(x, use_autocast)
        scaled_logits = all_logits / self.temperatures[:, None, None]

        study_groups = None
        single_study = False
        if meta_rows is not None and len(meta_rows) == n_imgs:
            sids = [str(row.get("Study_id", "")).strip() for row in meta_rows]
            if all(sids):
                first_sid = sids[0]
                if all(s == first_sid for s in sids):
                    single_study = True
                else:
                    group_map = {}
                    for idx, sid in enumerate(sids):
                        group_map.setdefault(sid, []).append(idx)
                    study_groups = list(group_map.values())

        if single_study:
            combined = self._pool_single_study_probs(scaled_logits)
            out = combined.float().expand(n_imgs, -1).contiguous().cpu().numpy()
            return np.clip(out, 0.0, 1.0)

        if study_groups is not None:
            combined = torch.zeros((n_imgs, CLASS_NUM), dtype=torch.float64, device=device)
            for idxs in study_groups:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                probs = self._pool_single_study_probs(scaled_logits.index_select(1, idx_t))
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
            study_max_alpha=study_max_alpha,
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
            net, _ = create_model(arch, pretrained=False, dropout=dropout, head_type=head_type)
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
                study_max_alpha=study_max_alpha,
            )
            .to(device)
            .eval(),
            config,
        )

    raise ValueError(f"未知的部署模型架构：{architecture!r}")
