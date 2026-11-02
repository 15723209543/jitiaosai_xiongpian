"""比赛预测入口：加载固定三模型，按 Study 输出十类完整概率 CSV。"""

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import (StudyDataset, collate_studies, create_model,
                   mean_member_probabilities, pool_study_logits)
from utils import (CONFIG_PATH, DATA_ROOT, MODEL_PATH, OUTPUT_PATH, Heartbeat,
                   group_records, load_records, write_submission_csv)


def load_predictor(device=None):
    """自编：只接受最终全量训练完毕且恰好有 D1/D2/E1 的单一 PTH。"""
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
    if not MODEL_PATH.is_file() or not CONFIG_PATH.is_file():
        raise FileNotFoundError("先运行 submission_new/code/train.py 的 final 阶段生成模型与配置")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    expected = {"D1", "D2", "E1"}
    if (checkpoint.get("architecture") != "efficientnet_v2_s_study_triple"
            or checkpoint.get("stage") != "final"
            or set(checkpoint.get("members", {})) != expected
            or config.get("architecture") != checkpoint["architecture"]
            or config.get("image_size") != checkpoint.get("image_size")):
        raise ValueError("PTH 与配置不匹配，或三成员尚未完成全量训练")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    models = []
    for name in ("D1", "D2", "E1"):
        model = create_model(pretrained=False)
        model.load_state_dict(checkpoint["members"][name], strict=True)
        models.append(model.to(device).eval())
    return models, config, device


@torch.inference_mode()
def predict_study(models, images, device):
    """复用参考报告：Study 内均值 logit→sigmoid；模型间均值概率。"""
    images = images.to(device)
    index = torch.zeros(len(images), device=device, dtype=torch.long)
    values = []
    for model in models:
        logits = pool_study_logits(model(images).float(), index, 1)[0]
        values.append(torch.sigmoid(logits.float()))
    return mean_member_probabilities(values).cpu().numpy().astype(np.float64)


def predict(output=OUTPUT_PATH):
    """自编：本文件唯一生成正式 submission.csv 的入口。"""
    if os.environ.get("CXR_NEW_CANDIDATE_PATH"):
        candidate_output = os.environ.get("CXR_NEW_OUTPUT")
        if not candidate_output or os.path.abspath(candidate_output) == os.path.abspath(OUTPUT_PATH):
            raise ValueError("开发候选必须指定非正式目录的 CXR_NEW_OUTPUT")
        output = candidate_output
    models, config, device = load_predictor()
    records = load_records(DATA_ROOT / "test.csv", DATA_ROOT / "test", labeled=False)
    groups = group_records(records)
    dataset = StudyDataset(groups, train=False, size=int(config["image_size"]))
    workers = int(os.environ.get("CXR_NUM_WORKERS", "0"))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers,
                        collate_fn=collate_studies, pin_memory=device.type == "cuda")
    subjects, studies, probabilities = [], [], []
    progress = Heartbeat("预测 test", len(dataset))
    for images, _, _, _, owners, study_ids in loader:
        probabilities.append(predict_study(models, images, device))
        subjects.extend(owners)
        studies.extend(study_ids)
        progress.update(len(studies))
    rows = write_submission_csv(subjects, studies, probabilities, output)
    print(f"已生成 {output}：{len(studies)} Study，{rows} 行；每 Study 十类完整概率。", flush=True)
    return output


if __name__ == "__main__":
    predict()
