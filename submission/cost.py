"""赛事耗时入口：与 predict.py 共用权重加载和单 Study 前向。"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from model import StudyDataset
from predict import load_predictor, predict_study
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
    groups = group_records(load_records(DATA_ROOT / "test.csv", DATA_ROOT / "test", labeled=False))
    dataset = StudyDataset(groups, train=False, size=int(config["image_size"]))
    by_dicom = {view["dicom"]: position for position, group in enumerate(groups)
                for view in group["views"]}
    expected = {}
    if OUTPUT_PATH.is_file():
        with OUTPUT_PATH.open(encoding="utf-8", newline="") as stream:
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
        probability = predict_study(models, image, device, config.get("ensemble_weights"))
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
    print(f"100 张×3 轮，端到端单张平均 {mean_ms:.3f} ms；设备={device}。", flush=True)


if __name__ == "__main__":
    main()
