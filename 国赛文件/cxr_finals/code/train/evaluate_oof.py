#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第四步：OOF 严格折外评估、多骨干融合权重搜索、最优全局 Gate 搜索与部署权重导出。

支持两种用法：
1) 单骨干多折直接评估与导出：
   python scripts/evaluate_oof.py \
       --ckpts work_dirs/efv2s/fold0_best.pth work_dirs/efv2s/fold1_best.pth work_dirs/efv2s/fold2_best.pth \
       --save_fp16 --export_dir work_dirs/exported_efv2s_3fold

2) 多骨干异构融合（相同 K 折划分下自动在 OOF 上搜索最优骨干配比）：
   python scripts/evaluate_oof.py \
       --groups efv2s:work_dirs/efv2s/f0.pth,work_dirs/efv2s/f1.pth,work_dirs/efv2s/f2.pth \
                convnext:work_dirs/cx/f0.pth,work_dirs/cx/f1.pth,work_dirs/cx/f2.pth \
       --search_weights --save_fp16 --export_dir work_dirs/exported_blend
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.metrics import (  # noqa: E402
    evaluate_finals_metrics,
    fit_temperature_scaling,
    search_best_gate,
    search_ensemble_weights,
)
from model import sha256_file  # noqa: E402


def sigmoid_np(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def cast_state_dict_fp16(state_dict):
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = v.detach().cpu().half()
        else:
            out[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
    return out


def build_group_oof(ckpts, temps):
    """汇总同一架构组（例如某主干的 3 折）的折外预测字典，返回 (labels, probs, logits)。"""
    study_probs, study_logits, study_cnt, study_labels = {}, {}, {}, {}
    for ckpt, temp in zip(ckpts, temps):
        val_ids = ckpt.get("val_study_ids") or []
        val_labels = ckpt.get("val_labels")
        val_logits = ckpt.get("best_val_logits")
        val_probs = ckpt.get("best_val_probs")
        if val_logits is not None:
            logits = np.asarray(val_logits, dtype=np.float64) / temp
            probs = sigmoid_np(logits)
        else:
            probs = np.asarray(val_probs, dtype=np.float64)
            p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
            logits = np.log(p_clip / (1.0 - p_clip))
        for sid, lbl, prob, logit in zip(val_ids, val_labels, probs, logits):
            if sid in study_labels and not np.array_equal(study_labels[sid], lbl):
                raise ValueError(f"不同折中同一 Study 标签冲突：{sid}")
            study_labels[sid] = lbl
            if sid not in study_probs:
                study_probs[sid] = prob.copy()
                study_logits[sid] = logit.copy()
                study_cnt[sid] = 1
            else:
                study_probs[sid] += prob
                study_logits[sid] += logit
                study_cnt[sid] += 1
    return (
        study_labels,
        {s: study_probs[s] / study_cnt[s] for s in study_probs},
        {s: study_logits[s] / study_cnt[s] for s in study_logits},
    )


def main():
    ap = argparse.ArgumentParser(description="OOF 指标评估、异构权重搜索与部署权重导出")
    ap.add_argument("--ckpts", nargs="+", default=[], help="单组检查点列表（与 --groups 二选一）")
    ap.add_argument("--groups", nargs="+", default=[],
                    help="多组异构检查点，格式：组名:ckpt1,ckpt2,ckpt3")
    ap.add_argument("--group_weights", nargs="+", type=float, default=None,
                    help="手动指定各组融合权重（与组数一致）")
    ap.add_argument("--search_weights", action="store_true",
                    help="在多组共享 OOF Study 上自动搜索最大化国赛主指标的组权重")
    ap.add_argument("--fit_temp", action="store_true",
                    help="在各子模型自身隔离验证折上拟合标量温度校准参数 T")
    ap.add_argument("--save_fp16", action="store_true",
                    help="以 FP16 存盘 model.pt（推荐，可减半文件体积，轻松 ≤ 500MB）")
    ap.add_argument("--ensemble_agg", choices=["prob_mean", "logit_mean"], default="prob_mean",
                    help="成员融合方式：prob_mean（概率加权，默认）或 logit_mean（温度校准 logit 加权后再 sigmoid）")
    ap.add_argument("--study_max_alpha", type=float, default=0.0,
                    help="单 Study 多视图混合池化系数：(1-a)*mean + a*max（默认 0.0）")
    ap.add_argument("--export_dir", default=None,
                    help="导出 model.pt 与 config.json 的目标目录（不传则仅打印 OOF 评估）")
    args = ap.parse_args()

    if bool(args.ckpts) == bool(args.groups):
        raise SystemExit("请二选一传入 --ckpts 或 --groups")

    group_specs = []
    if args.ckpts:
        group_specs.append(("ensemble", [Path(p).expanduser().resolve() for p in args.ckpts]))
    else:
        for item in args.groups:
            if ":" not in item:
                raise SystemExit(f"--groups 格式错误，应为 组名:ckpt1,ckpt2，实际：{item!r}")
            gname, plist = item.split(":", 1)
            paths = [Path(p.strip()).expanduser().resolve() for p in plist.split(",") if p.strip()]
            if not paths:
                raise SystemExit(f"组 {gname!r} 未包含有效检查点")
            group_specs.append((gname.strip(), paths))

    loaded_groups = []
    all_image_sizes = set()
    for gname, paths in group_specs:
        ckpts, temps = [], []
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            all_image_sizes.add(int(ck.get("image_size", 384)))
            t = 1.0
            if args.fit_temp and ck.get("best_val_logits") is not None and ck.get("val_labels") is not None:
                t, nll = fit_temperature_scaling(ck["val_labels"], ck["best_val_logits"])
                print(f"[temp] {gname}/{ck.get('member_name', p.stem)}: T={t} (val NLL={nll:.5f})")
            ckpts.append(ck)
            temps.append(t)
        labels_map, probs_map, logits_map = build_group_oof(ckpts, temps)
        sids = sorted(probs_map.keys())
        y_true = np.stack([labels_map[s] for s in sids], axis=0)
        y_prob = np.stack([probs_map[s] for s in sids], axis=0)
        gm = evaluate_finals_metrics(y_true, y_prob, gate=0.5)
        g_gate, g_f1 = search_best_gate(y_true, y_prob)
        print(
            f"[组 OOF] {gname:16s} ({len(ckpts)} 成员, {len(sids)} Study): "
            f"Main={gm['main_score']:.6f} (AUC={gm['macro_auc']:.6f}, AP={gm['macro_pr_auc']:.6f}) | "
            f"wF1@0.5={gm['weighted_f1']:.6f}, best@{g_gate}={g_f1:.6f}"
        )
        loaded_groups.append((gname, ckpts, temps, labels_map, probs_map, logits_map))

    if not all_image_sizes:
        raise SystemExit("未检测到有效的 image_size")
    image_size = max(all_image_sizes)
    if len(all_image_sizes) > 1:
        print(f"[多分辨率融合] 检测到混合分辨率 {sorted(all_image_sizes)} -> 推理输入采用 {image_size}px（其余成员在 GPU 自动重采样）")

    # 计算所有组共有的 OOF Study（保证严格同样本对齐对比与融合）
    common_sids = sorted(set.intersection(*(set(g[4].keys()) for g in loaded_groups)))
    if not common_sids:
        raise SystemExit("各组检查点之间没有共同的 OOF Study，无法融合评估")
    y_true_common = np.stack([loaded_groups[0][3][s] for s in common_sids], axis=0)
    group_prob_arrays = [
        np.stack([g[4][s] for s in common_sids], axis=0) for g in loaded_groups
    ]
    group_logit_arrays = [
        np.stack([g[5][s] for s in common_sids], axis=0) for g in loaded_groups
    ]
    search_arrays = group_logit_arrays if args.ensemble_agg == "logit_mean" else group_prob_arrays

    if args.group_weights is not None:
        if len(args.group_weights) != len(loaded_groups):
            raise SystemExit("--group_weights 数量必须等于组数")
        gw = np.asarray(args.group_weights, dtype=np.float64)
        gw = (gw / gw.sum()).tolist()
    elif args.search_weights and len(loaded_groups) > 1:
        gw, _ = search_ensemble_weights(y_true_common, search_arrays, agg=args.ensemble_agg)
        print(f"[权重搜索] OOF 最优组融合权重 ({args.ensemble_agg}): {dict(zip([g[0] for g in loaded_groups], gw))}")
    else:
        gw = [1.0 / len(loaded_groups)] * len(loaded_groups)

    blended_oof = (
        sigmoid_np(sum(w * arr for w, arr in zip(gw, group_logit_arrays)))
        if args.ensemble_agg == "logit_mean"
        else sum(w * arr for w, arr in zip(gw, group_prob_arrays))
    )
    m05 = evaluate_finals_metrics(y_true_common, blended_oof, gate=0.5)
    best_gate, best_f1 = search_best_gate(y_true_common, blended_oof)

    print("============================================================")
    print(f"[最终融合 OOF 评估] 共同 OOF Study 数 = {len(common_sids)} (仅评 1~9 类)")
    print(f"  组权重                        = {dict(zip([g[0] for g in loaded_groups], [round(x, 4) for x in gw]))}")
    print(f"  主指标 (0.5*AUC + 0.5*PR-AUC) = {m05['main_score']:.6f}")
    print(f"  Macro-AUC    (1~9类)          = {m05['macro_auc']:.6f}")
    print(f"  Macro-PR-AUC (1~9类, AP)      = {m05['macro_pr_auc']:.6f}")
    print(f"  副指标 wF1 @ Gate=0.5000      = {m05['weighted_f1']:.6f}")
    print(f"  副指标 wF1 @ Gate={best_gate:.4f}      = {best_f1:.6f}")
    print("  逐类 (1~9) AUC:", [round(x, 4) if x is not None else None for x in m05["per_class_auc"]])
    print("  逐类 (1~9) AP :", [round(x, 4) if x is not None else None for x in m05["per_class_ap"]])
    print("============================================================")

    if not args.export_dir:
        return

    export_dir = Path(args.export_dir).expanduser().resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    members, member_specs = {}, []
    used_names = set()
    for (gname, ckpts, temps, _, _, _), g_weight in zip(loaded_groups, gw):
        if g_weight <= 0:
            continue
        per_member_w = g_weight / len(ckpts)
        for idx, (ck, temp) in enumerate(zip(ckpts, temps)):
            base_name = ck.get("member_name") or f"{gname}_{idx}"
            name = base_name
            k = 1
            while name in used_names:
                name = f"{base_name}_{k}"
                k += 1
            used_names.add(name)
            state = ck["best_state"]
            members[name] = cast_state_dict_fp16(state) if args.save_fp16 else state
            member_specs.append(
                {
                    "name": name,
                    "group": gname,
                    "backbone": ck.get("backbone", "efficientnet_v2_s"),
                    "head_type": ck.get("head_type", "linear"),
                    "image_size": int(ck.get("image_size", image_size)),
                    "dropout": float(ck.get("dropout", 0.2)),
                    "weight": round(float(per_member_w), 6),
                    "temperature": float(temp),
                    "fold": ck.get("fold"),
                    "n_folds": ck.get("n_folds"),
                    "epoch": ck.get("epoch"),
                    "seed": ck.get("seed"),
                    "loss": ck.get("loss"),
                    "train_studies": ck.get("train_studies"),
                    "val_studies": ck.get("val_studies"),
                    "pretrained_url": ck.get("pretrained_url"),
                    "pretrained_filename": ck.get("pretrained_filename"),
                    "pretrained_sha256": ck.get("pretrained_sha256"),
                    "pretrained_license": ck.get("pretrained_license", "BSD-3-Clause"),
                    "val_main_score": ck.get("metrics", {}).get("main_score"),
                }
            )

    model_path = export_dir / "model.pt"
    cfg_path = export_dir / "config.json"
    tmp_m = model_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "architecture": "finals_study_ensemble",
            "image_size": image_size,
            "saved_dtype": "float16" if args.save_fp16 else "float32",
            "member_specs": member_specs,
            "members": members,
            "created_at": datetime.now().isoformat(),
        },
        tmp_m,
    )
    os.replace(tmp_m, model_path)

    cfg_payload = {
        "competition_stage": "national_finals",
        "architecture": "finals_study_ensemble",
        "image_size": image_size,
        "precision": "FP16",
        "saved_dtype": "float16" if args.save_fp16 else "float32",
        "study_agg": "logit_mean_then_sigmoid",
        "ensemble_agg": args.ensemble_agg,
        "study_max_alpha": float(args.study_max_alpha),
        "gate_threshold": best_gate,
        "member_specs": member_specs,
        "oof_summary": {
            "oof_studies": len(common_sids),
            "main_score": m05["main_score"],
            "macro_auc": m05["macro_auc"],
            "macro_pr_auc": m05["macro_pr_auc"],
            "weighted_f1_at_0_5": m05["weighted_f1"],
            "best_gate": best_gate,
            "weighted_f1_at_best_gate": best_f1,
        },
        "created_at": datetime.now().isoformat(),
    }
    cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    m_bytes = model_path.stat().st_size
    c_bytes = cfg_path.stat().st_size
    total_bytes = m_bytes + c_bytes
    total_mb = total_bytes / 1e6
    print(f"[export] model.pt    : {m_bytes:,} B | SHA-256={sha256_file(model_path)}")
    print(f"[export] config.json : {c_bytes:,} B | SHA-256={sha256_file(cfg_path)}")
    print(f"[export] 推理文件总计 : {total_bytes:,} B ({total_mb:.3f} MB) | 成员数={len(member_specs)}")
    if total_bytes > 500 * 1000 * 1000:
        print("[警告] 推理文件体积已超过 500MB 红线！请使用 --save_fp16 或减少成员数。")
    else:
        print("[OK] 体积 ≤ 500MB。下一步可用 scripts/benchmark_infer.py 实测单 Study 耗时（目标 ≤ 100ms）！")


if __name__ == "__main__":
    main()
