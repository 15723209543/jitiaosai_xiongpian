#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""国赛统一训练入口（支持零参数自动发现 data/ 开训，也支持 --config + CLI 全参数覆写）。

最简用法（把官方数据集放入 data/ 后直接运行）：
    python train.py
    # 或
    python scripts/train.py

高级用法：
    python scripts/train.py \
        --config configs/convnext_tiny_3fold.json \
        --dev_pairs /data/old/train.csv:/data/old/train /data/new/train.csv:/data/new/train \
        --fold all --out_dir work_dirs/convnext_tiny_3fold
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data import (  # noqa: E402
    discover_labeled_pairs,
    group_records,
    load_multi_records,
    parse_pair_arg,
    patient_group_folds,
)
from train.engine import train_fold  # noqa: E402
from model import BACKBONE_SPECS  # noqa: E402

DEFAULTS = {
    "run_name": "finals_exp",
    "mode": "patient_kfold",
    "arch": "efficientnet_v2_s",
    "n_folds": 3,
    "split_seed": 2026,
    "seed": 20261201,
    "image_size": 384,
    "loss": "bce_weighted",
    "max_pos_weight": 4.0,
    "asl_gamma_neg": 2.0,
    "asl_gamma_pos": 0.0,
    "asl_clip": 0.02,
    "focal_gamma": 2.0,
    "epochs": 20,
    "warmup_epochs": 2,
    "batch_size": 8,
    "grad_accum": 2,
    "val_batch_size": 8,
    "num_workers": 4,
    "head_lr": 5e-4,
    "backbone_lr": 1e-4,
    "weight_decay": 1e-4,
    "dropout": 0.2,
    "sam_rho": 0.05,
    "ema_decay": 0.999,
    "mixup_alpha": 0.2,
    "max_train_views": 2,
    "random_erasing": 0.0,
    "init_model_pt": None,
    "init_member": None,
    "freeze_until": 0,
    "num_threads": 14,
    "max_train_studies": 0,
    "rank_weight": 0.25,
    "twoway_weight": 0.12,
    "ap_weight": 0.20,
    "min_lr_ratio": 0.05,
    "warmup_epochs": 2,
    "weight_soup": True,
    "head_type": "linear",
    "drop_path": None,
    "aug_strength": "default",
    "balanced_power": 0.0,
    "finals_weight": 1.0,
    "bank_size": 512,
    "disjoint_weight": 0.05,
    "soft_labels_pt": None,
    "distill_alpha": 0.0,
    "teacher_logits_pt": None,
    "kd_weight": 0.0,
    "kd_temp": 2.0,
    "subsample_ratio": 1.0,
    "label_smoothing": 0.0,
    "mixstyle_p": 0.0,
}


def _auto_tune_batch_for_vram(cfg, device):
    """未手动指定 batch_size / grad_accum 时，按显存自动匹配防 OOM 配比（保持等效 batch=16）。"""
    if device.type != "cuda":
        return
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    eff_bs = int(cfg["batch_size"]) * max(1, int(cfg.get("grad_accum", 1)))
    if total_gb < 7.0:
        bs = 4
    elif total_gb < 12.0:
        bs = 8
    elif total_gb < 24.0:
        bs = 12
    else:
        bs = 16
    accum = max(1, round(eff_bs / bs))
    cfg["batch_size"] = bs
    cfg["grad_accum"] = accum
    cfg["val_batch_size"] = max(bs, 8)
    print(
        f"[auto-vram] 检测到 GPU 显存 {total_gb:.1f} GiB -> 自动匹配 batch_size={bs}, "
        f"grad_accum={accum} (等效 batch={bs * accum}；如需覆盖请手动传 --batch_size / --grad_accum)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="国赛合规 K 折训练脚本（支持放好 data/ 直接一键开训）")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "efv2s_3fold_bce.json"),
                    help="JSON 实验配置文件路径（默认 configs/efv2s_3fold_bce.json）")
    ap.add_argument("--data_dir", default=str(PROJECT_ROOT / "data"),
                    help="自动扫描官方数据集的目录（未传 --dev_pairs / --train_pairs 时生效）")
    ap.add_argument("--mode", choices=["patient_kfold", "official"], default=None)
    ap.add_argument("--dev_pairs", nargs="+", default=[],
                    help="patient_kfold 模式下的官方开发集 <csv>:<img_dir> 列表；不传则自动扫描 data/")
    ap.add_argument("--train_pairs", nargs="+", default=[],
                    help="official 模式下的官方训练集 <csv>:<img_dir> 列表")
    ap.add_argument("--val_pairs", nargs="+", default=[],
                    help="official 模式下的官方验证集 <csv>:<img_dir> 列表")
    ap.add_argument("--fold", default="all", help="训练折号（0/1/2/... 或 all，默认 all）")
    ap.add_argument("--out_dir", default=None,
                    help="检查点与日志输出目录（不传则自动写入 work_dirs/<run_name>/）")
    ap.add_argument("--pretrain_dir", default=str(PROJECT_ROOT.parent / "evidence"),
                    help="非医学预训练权重缓存目录（默认 pretrained/）")
    ap.add_argument("--pretrain_path", default=None, help="可选：直接指定某个本地预训练权重文件")
    ap.add_argument("--resume", action="store_true", help="从断点自动续训")
    ap.add_argument("--no_resume", action="store_true", help="强制从头训练，忽略断点")
    ap.add_argument("--auto_export", action="store_true",
                    help="全部折训练完成后自动运行 OOF 评估并导出 FP16 部署权重")
    ap.add_argument("--no_auto_export", action="store_true", help="关闭训完自动导出")

    # 允许通过命令行覆盖配置文件中的任意关键超参
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--arch", choices=sorted(BACKBONE_SPECS.keys()), default=None)
    ap.add_argument("--head_type", choices=["linear", "csra", "mldecoder", "mv_mldecoder"], default=None)
    ap.add_argument("--n_folds", type=int, default=None)
    ap.add_argument("--split_seed", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--loss", choices=["bce_weighted", "bce", "asl", "asl_rank", "asl_twoway_rank", "banked_asl_rank", "banked_ap_rank", "focal", "twoway"], default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--warmup_epochs", type=int, default=None)
    ap.add_argument("--min_lr_ratio", type=float, default=None)
    ap.add_argument("--rank_weight", type=float, default=None)
    ap.add_argument("--twoway_weight", type=float, default=None)
    ap.add_argument("--ap_weight", type=float, default=None)
    ap.add_argument("--drop_path", type=float, default=None)
    ap.add_argument("--aug_strength", choices=["default", "strong"], default=None)
    ap.add_argument("--balanced_power", type=float, default=None)
    ap.add_argument("--finals_weight", type=float, default=None)
    ap.add_argument("--bank_size", type=int, default=None)
    ap.add_argument("--disjoint_weight", type=float, default=None)
    ap.add_argument("--soft_labels_pt", default=None)
    ap.add_argument("--distill_alpha", type=float, default=None)
    ap.add_argument("--teacher_logits_pt", default=None)
    ap.add_argument("--kd_weight", type=float, default=None)
    ap.add_argument("--kd_temp", type=float, default=None)
    ap.add_argument("--subsample_ratio", type=float, default=None)
    ap.add_argument("--label_smoothing", type=float, default=None)
    ap.add_argument("--mixstyle_p", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--val_batch_size", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=None)
    ap.add_argument("--head_lr", type=float, default=None)
    ap.add_argument("--backbone_lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--sam_rho", type=float, default=None)
    ap.add_argument("--mixup_alpha", type=float, default=None)
    ap.add_argument("--max_train_views", type=int, default=None)
    ap.add_argument("--random_erasing", type=float, default=None)
    ap.add_argument("--init_model_pt", default=None, help="可选：从已有 model.pt 或 *_best.pth 权重继续微调")
    ap.add_argument("--init_member", default=None, help="当 --init_model_pt 含多成员时指定加载的成员名（如 D1 / D2）")
    ap.add_argument("--freeze_until", type=int, default=None, help="冻结 features[:freeze_until] 加速微调")
    ap.add_argument("--num_threads", type=int, default=None, help="CPU 线程数")
    ap.add_argument("--max_train_studies", type=int, default=None, help="可选：限制单轮训练 study 数（0 表示全量）")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.config and Path(args.config).is_file():
        cfg.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    for key in DEFAULTS:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val

    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "work_dirs" / cfg["run_name"])
    resume = bool(args.resume and not args.no_resume)
    auto_export = bool(args.auto_export and not args.no_auto_export)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}, torch={torch.__version__}", flush=True)
    if device.type == "cuda":
        print(f"[env] GPU={torch.cuda.get_device_name(0)}", flush=True)
        if args.batch_size is None and args.grad_accum is None:
            _auto_tune_batch_for_vram(cfg, device)

    mode = cfg["mode"]
    best_ckpts = []
    if mode == "patient_kfold":
        if args.dev_pairs:
            pairs = [parse_pair_arg(p) for p in args.dev_pairs]
        else:
            pairs = discover_labeled_pairs(args.data_dir)
            if not pairs:
                raise SystemExit(
                    f"\n[未找到数据集] 在 {Path(args.data_dir).resolve()} 目录中未发现带标签的官方 CSV 与图片！\n"
                    "请把下载的官方数据集解压放入 `data/` 目录（详见 `data/README.txt`），例如：\n"
                    "  data/old/train.csv + data/old/train/ + data/old/valid.csv + data/old/valid/\n"
                    "  data/new/train.csv + data/new/train/ + data/new/valid.csv + data/new/valid/\n"
                    "放好后直接重新运行 `python train.py` 即可！"
                )
            print(f"[自动发现数据] 共 {len(pairs)} 组官方有标签数据：", flush=True)
            for csv_p, img_d in pairs:
                print(f"  - CSV={csv_p} | IMG={img_d}", flush=True)

        all_groups = group_records(load_multi_records(pairs, labeled=True))
        n_folds = int(cfg["n_folds"])
        folds = patient_group_folds(all_groups, n_splits=n_folds, seed=int(cfg["split_seed"]))
        target_folds = list(range(n_folds)) if str(args.fold).lower() == "all" else [int(args.fold)]
        for f_id in target_folds:
            if not 0 <= f_id < n_folds:
                raise SystemExit(f"非法折编号 {f_id}，应在 0..{n_folds - 1}")
            val_groups = folds[f_id]
            train_groups = [g for idx, f in enumerate(folds) if idx != f_id for g in f]
            best_p = train_fold(
                fold_id=f_id,
                train_groups=train_groups,
                val_groups=val_groups,
                cfg=cfg,
                out_dir=out_dir,
                device=device,
                pretrain_dir=args.pretrain_dir,
                pretrain_path=args.pretrain_path,
                resume=resume,
            )
            best_ckpts.append(best_p)
    else:
        if args.train_pairs and args.val_pairs:
            t_pairs = [parse_pair_arg(p) for p in args.train_pairs]
            v_pairs = [parse_pair_arg(p) for p in args.val_pairs]
        else:
            t_pairs = discover_labeled_pairs(args.data_dir, split_filter="train")
            v_pairs = discover_labeled_pairs(args.data_dir, split_filter="valid")
            if not t_pairs or not v_pairs:
                raise SystemExit("official 模式未在 data/ 自动找到 train*.csv 与 valid*.csv，请手动传 --train_pairs 与 --val_pairs")
        train_groups = group_records(load_multi_records(t_pairs, labeled=True))
        val_groups = group_records(load_multi_records(v_pairs, labeled=True))
        max_tr = int(cfg.get("max_train_studies", 0) or 0)
        if 0 < max_tr < len(train_groups):
            import numpy as np
            rng = np.random.default_rng(int(cfg["split_seed"]))
            # 优先保留国赛新增域 study，并混入省赛罕见类与随机回放 study
            rare_or_new, others = [], []
            for g in train_groups:
                if g["labels"][:4].sum() > 0 or "人工智能_决赛" in str(g["views"][0]["path"]):
                    rare_or_new.append(g)
                else:
                    others.append(g)
            rng.shuffle(others)
            if len(rare_or_new) >= max_tr:
                rng.shuffle(rare_or_new)
                train_groups = rare_or_new[:max_tr]
            else:
                train_groups = rare_or_new + others[: max_tr - len(rare_or_new)]
            print(f"[official] 分层采样训练 study: {len(train_groups)} 个（含稀有类与国赛新增域）", flush=True)
        best_p = train_fold(
            fold_id=0,
            train_groups=train_groups,
            val_groups=val_groups,
            cfg=cfg,
            out_dir=out_dir,
            device=device,
            pretrain_dir=args.pretrain_dir,
            pretrain_path=args.pretrain_path,
            resume=resume,
        )
        best_ckpts.append(best_p)

    # 若全部折均已跑完且启用 --auto_export，自动做 OOF 评估并导出 FP16 部署模型
    eval_script = PROJECT_ROOT / "train" / "evaluate_oof.py"
    if not eval_script.is_file():
        eval_script = PROJECT_ROOT / "scripts" / "evaluate_oof.py"
    if auto_export and best_ckpts and eval_script.is_file():
        export_dir = out_dir.parent / f"exported_{cfg['run_name']}"
        print(f"\n[自动导出] 全部训练完成，正在评估 OOF 并导出 FP16 部署模型至 {export_dir} ...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(eval_script),
                "--ckpts",
                *[str(p) for p in best_ckpts],
                "--save_fp16",
                "--export_dir",
                str(export_dir),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
