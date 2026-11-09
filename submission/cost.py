"""赛事耗时入口：与 predict.py 共用权重加载和单 Study 前向。"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from model import StudyDataset
from predict import load_auxiliary, load_predictor, predict_study_with_aux
from utils import DATA_ROOT, OUTPUT_PATH, group_records, load_records, read_image


def image_paths(folder, count):
    """自编：只接受赛事指定数量的 JPG/PNG 文件。"""
    paths = sorted(path for path in Path(folder).rglob("*")
                   if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(paths) != count:
        raise ValueError(f"{folder} 应有 {count} 张图片，实际 {len(paths)} 张")
    return paths


def main():
    """自编：五张预热、100 张逐张串行三轮，含读取和预处理但不含模型加载。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("pictures_100")
    parser.add_argument("pictures_5")
    args = parser.parse_args()
    models, config, device = load_predictor()
    aux_path = os.environ.get("CXR_AUX_CONVNEXT_PATH")
    auxiliary = load_auxiliary(aux_path, device)
    blend_mode = os.environ.get("CXR_AUX_BLEND_MODE", "add").lower()
    if blend_mode == "replace_e1" and auxiliary is None:
        raise ValueError("替换 E1 需要指定 CXR_AUX_CONVNEXT_PATH")
    reference_path = Path(os.environ.get("CXR_NEW_OUTPUT", "")) if auxiliary is not None else OUTPUT_PATH
    if auxiliary is not None and not reference_path.is_file():
        raise ValueError("候选耗时核验需要指向已生成 CSV 的 CXR_NEW_OUTPUT")
    groups = group_records(load_records(DATA_ROOT / "test.csv", DATA_ROOT / "test", labeled=False))
    dataset = StudyDataset(groups, train=False, size=int(config["image_size"]))
    by_dicom = {view["dicom"]: position for position, group in enumerate(groups)
                for view in group["views"]}
    expected = {}
    if reference_path.is_file():
        with reference_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                expected.setdefault(row["Study_id"], {})[int(row["Predict_class"])] = float(row["Probability"])

    def once(path):
        started = time.perf_counter()
        position = by_dicom.get(path.stem)
        if position is None:
            # 主办方的预热图可能不在无标签 test.csv 中；此时只做单图预热。
            image = dataset.transform(read_image(path, int(config["image_size"]))).unsqueeze(0)
            study = None
        else:
            # 测试图按正式 predict.py 的 Study 全视图规则计算，保持提交概率一致。
            image, _, _, _, study = dataset[position]
        probability = predict_study_with_aux(models, image, device, config, auxiliary,
                                             blend_mode)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if probability.shape != (10,) or not np.isfinite(probability).all():
            raise ValueError("推理结果必须是十个有限概率")
        if study in expected:
            reference = expected[study]
            if set(reference) != set(range(1, 11)) or max(
                    abs(probability[number - 1] - reference[number]) for number in range(1, 11)) > 1e-3:
                raise ValueError(f"cost.py 与 submission.csv 概率不一致：{study}")
        return (time.perf_counter() - started) * 1000

    warmup = image_paths(args.pictures_5, 5)
    measured = image_paths(args.pictures_100, 100)
    for path in warmup:
        once(path)
    runs = [[once(path) for path in measured] for _ in range(3)]
    mean_ms = float(np.asarray(runs).mean())
    p95_ms = float(np.percentile(np.asarray(runs), 95))
    print(f"100 张×3 轮，端到端单张平均 {mean_ms:.3f} ms，"
          f"P95 {p95_ms:.3f} ms；设备={device}。", flush=True)


if __name__ == "__main__":
    main()
