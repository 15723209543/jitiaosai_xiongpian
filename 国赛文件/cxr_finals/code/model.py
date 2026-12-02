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
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_pretrain_weights(arch, cache_dir, pretrain_path=None):
    """仅训练期调用：缓存并核验官方非医学 ImageNet-1K 预训练权重，返回 (路径, 完整 SHA-256)。"""
    arch = str(arch).lower()
    if arch not in BACKBONE_SPECS:
        raise ValueError(f"不支持的主干：{arch}，可选：{sorted(BACKBONE_SPECS)}")
    spec = BACKBONE_SPECS[arch]
    path = Path(pretrain_path) if pretrain_path else (Path(cache_dir) / spec["filename"])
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


def create_model(arch="efficientnet_v2_s", pretrained=False, dropout=0.2,
                 pretrain_dir=None, pretrain_path=None):
    """构建合规非医学主干网络。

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
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch in {"convnext_tiny", "convnext_small"}:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch == "swin_v2_t":
        in_features = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    elif arch == "densenet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASS_NUM))
    else:
        raise ValueError(f"未配置分类头替换逻辑：{arch}")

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

    def __init__(self, members, member_names, weights, temperatures=None, image_size=384):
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
        self._fast_fp16 = False
        self._channels_last = False
        self.register_buffer("member_weights", torch.as_tensor(w, dtype=torch.float64))
        self.register_buffer("temperatures", torch.as_tensor(temps, dtype=torch.float32))

    def optimize_for_inference(self, device, use_fp16=True):
        """无损推理加速：在 FP32 下折叠 Conv2d+BN；纯 CNN 用 half+channels_last，含 Transformer 时自动回退 autocast(fp16) 防溢出。"""
        self.eval()
        for member in self.members:
            fuse_conv_bn_inplace(member)
        has_transformer = any(
            "swin" in type(m).__name__.lower() or "transformer" in type(m).__name__.lower()
            for m in self.members
        )
        if use_fp16 and device.type == "cuda" and not has_transformer:
            for member in self.members:
                member.to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
            self._fast_fp16 = True
            self._channels_last = True
        else:
            for member in self.members:
                member.to(device=device, dtype=torch.float32)
            self._fast_fp16 = False
            self._channels_last = False
        self.member_weights = self.member_weights.to(device=device, dtype=torch.float64)
        self.temperatures = self.temperatures.to(device=device, dtype=torch.float32)
        return self

    def forward(self, x):
        if self._fast_fp16 and x.device.type == "cuda":
            x_in = x.to(dtype=torch.float16, memory_format=torch.channels_last)
        else:
            x_in = x
        probs = None
        for idx, member in enumerate(self.members):
            logits = member(x_in).float() / self.temperatures[idx]
            p = torch.sigmoid(logits).double() * self.member_weights[idx]
            probs = p if probs is None else (probs + p)
        return probs.float()

    @torch.inference_mode()
    def predict_batch_probs(self, batch, device, use_fp16=True, meta_rows=None):
        """国赛 predict_and_cost.py 专用批推理入口（严格单 Study 内 logit 平均，零跨 Study 信息流）。"""
        fast_fp16 = self._fast_fp16 and device.type == "cuda"
        if fast_fp16:
            x = batch.to(device=device, dtype=torch.float16, non_blocking=True)
            if self._channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
        else:
            x = batch.to(device, non_blocking=True)
        n_imgs = x.shape[0]
        use_autocast = (not fast_fp16) and bool(use_fp16 and device.type == "cuda")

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
            combined = None
            for m_idx, member in enumerate(self.members):
                if use_autocast:
                    with torch.autocast(device.type, dtype=torch.float16, enabled=True):
                        logits = member(x)
                else:
                    logits = member(x)
                mean_logit = logits.float().mean(dim=0, keepdim=True) / self.temperatures[m_idx]
                p = torch.sigmoid(mean_logit).double() * self.member_weights[m_idx]
                combined = p if combined is None else (combined + p)
            out = combined.float().expand(n_imgs, -1).contiguous().cpu().numpy()
            return np.clip(out, 0.0, 1.0)

        if study_groups is not None:
            combined = torch.zeros((n_imgs, CLASS_NUM), dtype=torch.float64, device=device)
            group_tensors = [torch.tensor(idxs, dtype=torch.long, device=device) for idxs in study_groups]
            for m_idx, member in enumerate(self.members):
                if use_autocast:
                    with torch.autocast(device.type, dtype=torch.float16, enabled=True):
                        logits = member(x)
                else:
                    logits = member(x)
                logits_f = logits.float() / self.temperatures[m_idx]
                weight = self.member_weights[m_idx]
                for idx_t in group_tensors:
                    if idx_t.numel() == 1:
                        combined[idx_t] += torch.sigmoid(logits_f[idx_t]).double() * weight
                    else:
                        mean_logit = logits_f.index_select(0, idx_t).mean(dim=0, keepdim=True)
                        p = torch.sigmoid(mean_logit).double() * weight
                        combined.index_add_(0, idx_t, p.expand(idx_t.numel(), -1))
            return np.clip(combined.float().cpu().numpy(), 0.0, 1.0)

        combined = None
        for m_idx, member in enumerate(self.members):
            if use_autocast:
                with torch.autocast(device.type, dtype=torch.float16, enabled=True):
                    logits = member(x)
            else:
                logits = member(x)
            p = torch.sigmoid(logits.float() / self.temperatures[m_idx]).double() * self.member_weights[m_idx]
            combined = p if combined is None else (combined + p)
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
        return StudyEnsemble(members, member_names, weights, temperatures, image_size).to(device).eval(), config

    if architecture == "finals_study_ensemble":
        specs = config.get("member_specs") or checkpoint.get("member_specs")
        if not specs:
            raise ValueError("finals_study_ensemble 缺少 member_specs")
        members, member_names, weights, temperatures = [], [], [], []
        for spec in specs:
            name = spec["name"]
            arch = spec.get("backbone", "efficientnet_v2_s")
            dropout = float(spec.get("dropout", 0.2))
            net, _ = create_model(arch, pretrained=False, dropout=dropout)
            state = checkpoint["members"][name]
            # 兼容旧 ConvNeXtCandidate 的 backbone. 前缀
            if arch.startswith("convnext") and any(k.startswith("backbone.") for k in state):
                state = {k[len("backbone."):]: v for k, v in state.items()}
            net.load_state_dict(state, strict=True)
            members.append(net)
            member_names.append(name)
            weights.append(float(spec.get("weight", 1.0)))
            temperatures.append(float(spec.get("temperature", 1.0)))
        return StudyEnsemble(members, member_names, weights, temperatures, image_size).to(device).eval(), config

    raise ValueError(f"未知的部署模型架构：{architecture!r}")
