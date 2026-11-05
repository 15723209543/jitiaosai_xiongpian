"""Compare prespecified pair/triple recipes on official valid and save candidates.

Only trusted local training checkpoints are loaded. Hidden test labels are never read.
The formal submission directory is never modified by this script.
"""

import gc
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
from utils import DATA_ROOT, GATES, PRETRAIN_SHA256, group_records, load_records  # noqa: E402


RECORD = ROOT / "项目文档" / "训练记录" / "submission"
CHECKPOINTS = RECORD / "检查点"
OUT = RECORD / "联合候选_20261105"
BASELINE = 0.813379464744


def read_member(path, member, count):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    predictions = np.asarray(saved.get("best_predictions"), dtype=np.float64)
    if (saved.get("stage") != "develop" or saved.get("recipe", {}).get("name") != member
            or saved.get("image_size") != 384 or predictions.shape != (count, 10)
            or not np.isfinite(predictions).all() or saved.get("best_state") is None):
        raise ValueError(f"Invalid or mismatched validation checkpoint: {path}")
    result = dict(predictions=predictions, state=saved["best_state"], epoch=saved["epoch"],
                  best_auc=saved["best_auc"], source=str(path))
    del saved
    gc.collect()
    return result


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_candidate(name, choices, weights, auc, train_count, valid_count):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    names = list(choices)
    triple = len(names) == 3
    architecture = "efficientnet_v2_s_study_triple" if triple else "efficientnet_v2_s_study_pair"
    model = dict(architecture=architecture, stage="develop_fixed", image_size=384,
                 members={key: choices[key]["state"] for key in names},
                 gates=list(GATES), pretrained_sha256=PRETRAIN_SHA256,
                 train_studies=train_count, valid_studies=valid_count,
                 created_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
    config = dict(architecture=architecture, stage="develop_fixed", image_size=384,
                  members=names, ensemble_weights=weights,
                  member_source={key: choices[key]["source"] for key in names},
                  member_epoch={key: choices[key]["epoch"] for key in names},
                  valid_study_macro_auc=auc, train_studies=train_count,
                  valid_studies=valid_count, official_score=None,
                  candidate_note="2026-11-05 train-only ASL candidate; official score unknown",
                  pretrained_sha256=PRETRAIN_SHA256, gates=list(GATES),
                  created_at=model["created_at"])
    model_path = folder / "model.pt"
    temporary = folder / "model.pt.tmp"
    torch.save(model, temporary)
    os.replace(temporary, model_path)
    config_path = folder / "config.json"
    temporary_config = folder / "config.json.tmp"
    temporary_config.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_config, config_path)
    if model_path.stat().st_size >= 500_000_000:
        raise ValueError("Candidate model exceeds the 500 MB competition limit")
    return dict(model=str(model_path), config=str(config_path),
                model_bytes=model_path.stat().st_size, model_sha256=sha256(model_path),
                config_sha256=sha256(config_path), auc=auc)


def main():
    validation = group_records(load_records(DATA_ROOT / "valid.csv", DATA_ROOT / "valid"))
    labels = np.stack([item["labels"] for item in validation])
    count = len(validation)
    old_d1 = read_member(CHECKPOINTS / "develop_D1.pth", "D1", count)
    new_d1 = read_member(CHECKPOINTS / "develop_D1_asl_from_D1.pth", "D1", count)
    new_d2 = read_member(CHECKPOINTS / "develop_D2_asl_from_D2.pth", "D2", count)
    new_e1 = read_member(CHECKPOINTS / "develop_E1_asl_from_E1.pth", "E1", count)
    d1_options = {"original_D1": old_d1, "ASL_D1": new_d1}
    pair_scores = {key: macro_auc(labels, 0.6 * value["predictions"]
                                  + 0.4 * new_d2["predictions"])
                   for key, value in d1_options.items()}
    triple_scores = {key: macro_auc(labels, 0.54 * value["predictions"]
                                    + 0.36 * new_d2["predictions"]
                                    + 0.10 * new_e1["predictions"])
                     for key, value in d1_options.items()}
    pair_key = max(pair_scores, key=pair_scores.get)
    triple_key = max(triple_scores, key=triple_scores.get)
    pair = save_candidate("pair", {"D1": d1_options[pair_key], "D2": new_d2},
                          [0.6, 0.4], pair_scores[pair_key], 18513, count)
    triple = save_candidate("triple", {"D1": d1_options[triple_key],
                                       "D2": new_d2, "E1": new_e1},
                            [0.54, 0.36, 0.10], triple_scores[triple_key], 18513, count)
    selected_name = "triple" if triple["auc"] > pair["auc"] else "pair"
    selected = triple if selected_name == "triple" else pair
    report = dict(baseline_auc=BASELINE, pair_scores=pair_scores,
                  triple_scores=triple_scores, selected_name=selected_name,
                  selected=selected, pair=pair, triple=triple,
                  improved_over_formal=selected["auc"] > BASELINE,
                  selected_csv=str(OUT / selected_name / "submission_candidate.csv"))
    report_path = OUT / "comparison.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
