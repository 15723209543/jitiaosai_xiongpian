"""从可信检查点组装 D1/D2/E1；仅用官方 valid 标签核验，绝不读 test 标签。"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "submission" / "code"))
from train import macro_auc  # noqa: E402
from utils import DATA_ROOT, group_records, load_records  # noqa: E402

RECORD = ROOT / "项目文档" / "训练记录" / "submission"
SOURCE = RECORD / "检查点" / "develop_E1_asl_from_E1_soup20261105.pth"
OUT = RECORD / "联合候选_20261106" / "triple"
FORMAL_MODEL = ROOT / "submission" / "model" / "model.pt"
FORMAL_CONFIG = ROOT / "submission" / "model" / "config.json"
BASELINE = 0.8146433421951411


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    valid = group_records(load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid"))
    labels = np.stack([item["labels"] for item in valid])
    old = torch.load(FORMAL_MODEL, map_location="cpu", weights_only=True)
    config = json.loads(FORMAL_CONFIG.read_text(encoding="utf-8"))
    saved = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if (old.get("architecture") != "efficientnet_v2_s_study_triple"
            or list(old.get("members", {})) != ["D1", "D2", "E1"]
            or config.get("ensemble_weights") != [0.54, 0.36, 0.1]
            or saved.get("stage") != "develop"
            or saved.get("recipe", {}).get("name") != "E1"
            or saved.get("image_size") != 384
            or saved.get("best_state") is None):
        raise ValueError("正式三成员或新 E1 检查点身份不匹配")
    fixed = []
    for name, file in (("D1", "develop_D1.pth"),
                       ("D2", "develop_D2_asl_from_D2.pth")):
        part = torch.load(SOURCE.parent / file, map_location="cpu", weights_only=False)
        if (part.get("recipe", {}).get("name") != name
                or not all(torch.equal(part["best_state"][k], v)
                           for k, v in old["members"][name].items())):
            raise ValueError(f"正式 {name} 权重与固定 valid 概率检查点不一致")
        pred = np.asarray(part["best_predictions"], dtype=np.float64)
        if pred.shape != (len(valid), 10) or not np.isfinite(pred).all():
            raise ValueError(f"{name} valid 概率不完整")
        fixed.append(pred)
        del part
    e1 = np.asarray(saved["best_predictions"], dtype=np.float64)
    if e1.shape != (len(valid), 10) or not np.isfinite(e1).all():
        raise ValueError("E1 valid 概率不完整")
    auc = macro_auc(labels, 0.54 * fixed[0] + 0.36 * fixed[1] + 0.10 * e1)
    if abs(auc - saved["best_auc"]) > 1e-10 or auc <= BASELINE:
        raise ValueError(f"新候选未严格提升或 AUC 不一致：{auc}")
    OUT.mkdir(parents=True, exist_ok=True)
    model = dict(old)
    model["members"] = dict(old["members"])
    model["members"]["E1"] = saved["best_state"]
    model["created_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    meta = dict(config)
    meta["member_epoch"] = dict(config["member_epoch"], E1=saved["epoch"])
    meta["valid_study_macro_auc"] = auc
    meta["official_score"] = None
    meta["candidate_note"] = "2026-11-06 E1 weight soup; official score unknown"
    meta["created_at"] = model["created_at"]
    model_path = OUT / "model.pt"
    tmp = OUT / "model.pt.tmp"
    torch.save(model, tmp)
    os.replace(tmp, model_path)
    config_path = OUT / "config.json"
    tmp = OUT / "config.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, config_path)
    if model_path.stat().st_size >= 500_000_000:
        raise ValueError("模型超过比赛500MB限制")
    print(json.dumps(dict(epoch=saved["epoch"], auc=auc, baseline=BASELINE,
                          model=str(model_path), model_bytes=model_path.stat().st_size,
                          model_sha256=sha(model_path), config_sha256=sha(config_path)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
