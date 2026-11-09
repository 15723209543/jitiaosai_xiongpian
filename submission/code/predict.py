"""比赛预测入口：支持已评分双成员和完整三成员部署，按 Study 输出概率。"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import (ConvNeXtCandidate, StudyDataset, collate_studies, create_model,
                   mean_member_probabilities, pool_study_logits)
from utils import (CONFIG_PATH, DATA_ROOT, MODEL_PATH, OUTPUT_PATH, Heartbeat,
                   group_records, load_records, write_submission_csv)


def load_predictor(device=None):
    """加载经过校验的双成员阶段模型或三成员全量模型。"""
    torch.set_num_threads(int(os.environ.get("CXR_NUM_THREADS", "4")))
    candidate = os.environ.get("CXR_NEW_CANDIDATE_PATH")
    if candidate:
        checkpoint = torch.load(candidate, map_location="cpu", weights_only=False)
        if (checkpoint.get("stage") != "develop"
                or checkpoint.get("best_state") is None
                or checkpoint.get("image_size") != 384):
            raise ValueError("开发候选必须来自 train-only 阶段的已验证轮次")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = create_model(pretrained=False)
        model.load_state_dict(checkpoint["best_state"], strict=True)
        return [model.to(device).eval()], {"image_size": 384,
                                          "candidate_auc": checkpoint["best_auc"]}, device
    alternate = os.environ.get("CXR_NEW_DEPLOY_MODEL_PATH")
    model_path = Path(alternate).resolve() if alternate else MODEL_PATH
    config_path = model_path.with_name("config.json") if alternate else CONFIG_PATH
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("缺少部署模型或同目录 config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    variants = {
        "efficientnet_v2_s_study_pair": ("develop_fixed", ("D1", "D2")),
        "efficientnet_v2_s_study_triple": (("final", "develop_fixed"), ("D1", "D2", "E1")),
    }
    architecture = checkpoint.get("architecture")
    if architecture not in variants:
        raise ValueError("未知的部署模型架构")
    expected_stage, member_names = variants[architecture]
    valid_stage = (checkpoint.get("stage") in expected_stage
                   if isinstance(expected_stage, tuple)
                   else checkpoint.get("stage") == expected_stage)
    if (not valid_stage
            or set(checkpoint.get("members", {})) != set(member_names)
            or config.get("architecture") != architecture
            or config.get("stage") != checkpoint.get("stage")
            or config.get("image_size") != checkpoint.get("image_size")
            or int(checkpoint.get("image_size", 0)) != 384):
        raise ValueError("PTH 与配置不匹配，或成员训练尚未完成")
    weights = config.get("ensemble_weights")
    if weights is not None:
        values = np.asarray(weights, dtype=np.float64)
        if (values.shape != (len(member_names),) or not np.isfinite(values).all()
                or (values < 0).any() or abs(float(values.sum()) - 1.0) > 1e-8):
            raise ValueError("融合权重必须与成员数量一致，非负且总和为 1")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    memory_fraction = os.environ.get("CXR_GPU_MEMORY_FRACTION")
    if device.type == "cuda" and memory_fraction:
        fraction = float(memory_fraction)
        if not 0 < fraction <= 1:
            raise ValueError("CXR_GPU_MEMORY_FRACTION 必须在 (0,1] 内")
        torch.cuda.set_per_process_memory_fraction(fraction, device=device.index or 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    models = []
    for name in member_names:
        model = create_model(pretrained=False)
        model.load_state_dict(checkpoint["members"][name], strict=True)
        models.append(model.to(device).eval())
    return models, config, device


@torch.inference_mode()
def predict_study(models, images, device, weights=None):
    """复用参考报告：Study 内均值 logit→sigmoid；模型间均值概率。"""
    images = images.to(device)
    index = torch.zeros(len(images), device=device, dtype=torch.long)
    values = []
    for model in models:
        logits = pool_study_logits(model(images).float(), index, 1)[0]
        values.append(torch.sigmoid(logits.float()))
    if weights is None:
        combined = mean_member_probabilities(values)
    else:
        factors = torch.as_tensor(weights, dtype=torch.float64, device=device)
        if factors.shape != (len(values),) or not torch.isfinite(factors).all():
            raise ValueError("融合权重与模型数量不匹配")
        combined = (torch.stack([value.double() for value in values]) * factors[:, None]).sum(0)
    return combined.cpu().numpy().astype(np.float64)


def load_auxiliary(path, device):
    """加载独立候选；正式三成员入口不读取额外权重。"""
    if not path:
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (checkpoint.get("architecture") != "convnext_study"
            or checkpoint.get("best_state") is None
            or checkpoint.get("image_size") != 384
            or checkpoint.get("valid_studies") != 859):
        raise ValueError("ConvNeXt 候选检查点不完整或验证集身份不符")
    auxiliary = ConvNeXtCandidate()
    auxiliary.load_state_dict(checkpoint["best_state"], strict=True)
    return auxiliary.to(device).eval()


def predict_study_with_aux(models, images, device, config, auxiliary=None, blend_mode="add"):
    """预测和耗时入口共用候选融合规则。"""
    if blend_mode not in {"add", "replace_e1"}:
        raise ValueError("CXR_AUX_BLEND_MODE 只能为 add 或 replace_e1")
    if blend_mode == "replace_e1":
        if auxiliary is None or config.get("members") != ["D1", "D2", "E1"]:
            raise ValueError("仅三成员正式模型可用 ConvNeXt 替换 E1")
        original = predict_study(models[:2], images, device, [.6, .4])
    else:
        original = predict_study(models, images, device, config.get("ensemble_weights"))
    if auxiliary is None:
        return original
    with torch.inference_mode():
        logits = auxiliary(images.to(device)).float().mean(dim=0)
        extra = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return .8 * original + .2 * extra


def predict(output=OUTPUT_PATH):
    """自编：本文件唯一生成正式 submission.csv 的入口。"""
    aux_path = os.environ.get("CXR_AUX_CONVNEXT_PATH")
    aux_blend_mode = os.environ.get("CXR_AUX_BLEND_MODE", "add").lower()
    if aux_blend_mode not in {"add", "replace_e1"}:
        raise ValueError("CXR_AUX_BLEND_MODE 只能为 add 或 replace_e1")
    if aux_blend_mode != "add" and not aux_path:
        raise ValueError("替换 E1 需要指定 CXR_AUX_CONVNEXT_PATH")
    if (os.environ.get("CXR_NEW_CANDIDATE_PATH") or os.environ.get("CXR_NEW_DEPLOY_MODEL_PATH")
            or aux_path):
        candidate_output = os.environ.get("CXR_NEW_OUTPUT")
        if not candidate_output or os.path.abspath(candidate_output) == os.path.abspath(OUTPUT_PATH):
            raise ValueError("候选模型必须指定非正式目录的 CXR_NEW_OUTPUT")
        output = candidate_output
    models, config, device = load_predictor()
    auxiliary = load_auxiliary(aux_path, device)
    records = load_records(DATA_ROOT / "test.csv", DATA_ROOT / "test", labeled=False)
    groups = group_records(records)
    dataset = StudyDataset(groups, train=False, size=int(config["image_size"]))
    workers = int(os.environ.get("CXR_NUM_WORKERS", "0"))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers,
                        collate_fn=collate_studies, pin_memory=device.type == "cuda")
    subjects, studies, probabilities = [], [], []
    progress = Heartbeat("预测 test", len(dataset))
    for images, _, _, _, owners, study_ids in loader:
        original = predict_study_with_aux(models, images, device, config, auxiliary,
                                          aux_blend_mode)
        probabilities.append(original)
        subjects.extend(owners)
        studies.extend(study_ids)
        progress.update(len(studies))
    rows = write_submission_csv(subjects, studies, probabilities, output)
    print(f"已生成 {output}：{len(studies)} Study，{rows} 行；每 Study 十类完整概率。", flush=True)
    return output


if __name__ == "__main__":
    predict()
