#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_and_cost.py —— 人工智能挑战赛国赛（决赛）推理与耗时评测脚本
基于官方优化模板开发：
- 在训练项目内运行时，可通过 --model_dir 或环境变量指定模型目录进行本地基准测试；
- 经 scripts/pack_submission.py 打包入最终提交包后，自动纯离线读取同包 model/model.pt 与 model/config.json。

官方评测接口约定:
    python code/predict_and_cost.py \
        --data_root <图片根目录绝对路径> \
        --meta      <test_merge.csv 绝对路径> \
        --out_dir   <输出目录绝对路径> \
        [--num_workers 4] [--batch_size 32]
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent

# 双环境兼容导入：既支持提交包结构 (code/model.py + code/utils/)，也支持训练项目结构 (src/)
if (_THIS_DIR / "model.py").is_file():
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from model import load_deployment_ensemble  # noqa: E402
    from utils.data import preprocess_bgr  # noqa: E402
elif (_PARENT_DIR / "src" / "models.py").is_file():
    if str(_PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(_PARENT_DIR))
    from src.data import preprocess_bgr  # noqa: E402
    from src.models import load_deployment_ensemble  # noqa: E402
else:
    raise ImportError("无法定位模型模块（未找到同级 model.py 或上级 src/models.py）")


# ======================================================================
# 固定配置（写死, 不从命令行传入; 打包前由 export/pack 脚本或手动同步修改）
# ======================================================================
USE_FP16 = True          # CUDA 上启用 fp16 混合精度加速; CPU 自动退化为 fp32
NUM_CLASSES = 10         # 多标签类别数（1-10）; 第 10 类不参与评分但必须提交
IMAGE_SIZE = 384         # 推理输入分辨率（必须与训练时一致）
GATE_THRESHOLD = 0.5     # 全局 F1 二值化阈值, 写入 Gate 列首行
STUDY_AGG = "mean"       # study 级多图聚合方式: "mean"（均值, 推荐）或 "max"（取最大）
WRITE_GATE = True        # 是否输出 Gate 列; 判分脚本支持该列
COST_STUDIES = 100       # 阶段一正式计时 study 数（batch=1 串行, study 内多图合并一次前向）
COST_WARMUP = 5          # 阶段一预热 study 数（不计时）
COST_SEED = 2026         # 阶段一抽样随机种子（保持官方默认值，勿改）

# 仅在本地 scripts/benchmark_infer.py 测速时按候选模型 config.json 同步分辨率与阈值；
# 正式提交运行无此环境变量，严格使用上方固定配置。
_BENCH_DIR = os.environ.get("CXR_BENCHMARK_MODEL_DIR", "").strip()
if _BENCH_DIR:
    _bench_cfg_path = Path(_BENCH_DIR).expanduser().resolve() / "config.json"
    if _bench_cfg_path.is_file():
        _bench_cfg = json.loads(_bench_cfg_path.read_text(encoding="utf-8"))
        IMAGE_SIZE = int(_bench_cfg.get("image_size", IMAGE_SIZE))
        GATE_THRESHOLD = float(_bench_cfg.get("gate_threshold", GATE_THRESHOLD))


# ======================================================================
# 选手代码区（纯离线加载权重、与训练一致的预处理、单 Study 内多图聚合推理）
# ======================================================================

def _resolve_model_dir():
    # 本地 benchmark 时允许通过环境变量指向导出的候选目录；正式提交包默认加载 ../model
    override = os.environ.get("CXR_BENCHMARK_MODEL_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return _PARENT_DIR / "model"


def load_model(device):
    """纯离线加载 model.pt 与 config.json；整个脚本只调用一次，不触发联网下载。"""
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)
    model_dir = _resolve_model_dir()
    ensemble, config = load_deployment_ensemble(
        model_dir / "model.pt", model_dir / "config.json", device
    )
    if int(config.get("image_size", IMAGE_SIZE)) != IMAGE_SIZE:
        raise ValueError(
            f"config.json image_size={config.get('image_size')} 与脚本 IMAGE_SIZE={IMAGE_SIZE} 不一致"
        )
    use_fp16 = USE_FP16 and device.type == "cuda"
    ensemble.optimize_for_inference(device, use_fp16=use_fp16)
    print(
        f"[model] 已离线加载 {len(ensemble.members)} 个成员: {ensemble.member_names}, "
        f"weights={[round(w, 4) for w in ensemble.member_weights.tolist()]}, "
        f"image_size={IMAGE_SIZE}, fast_fp16={ensemble._fast_fp16}",
        flush=True,
    )
    return ensemble.eval()


def preprocess(img_bgr):
    """单张图预处理: cv2 BGR ndarray -> (3, IMAGE_SIZE, IMAGE_SIZE) float32 ImageNet 归一化张量。"""
    return preprocess_bgr(img_bgr, size=IMAGE_SIZE)


def predict_batch(model, batch, device, use_fp16, meta_rows=None):
    """对一个 batch 推理（仅在单个 Study_id 内部聚合多图 logit，严格禁止跨 Study/跨患者信息流）。"""
    probs = model.predict_batch_probs(
        batch=batch, device=device, use_fp16=use_fp16, meta_rows=meta_rows
    )
    if probs.shape != (batch.shape[0], NUM_CLASSES):
        raise ValueError(
            f"模型输出概率形状应为 ({batch.shape[0]}, {NUM_CLASSES}), 实际 {tuple(probs.shape)}"
        )
    return probs.astype(np.float32, copy=False)


# ======================================================================
# 以下为官方框架代码, 保持原样未修改
# ======================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

_WARNED = set()


def _warn_once(key, msg):
    """同一类问题只提示一次, 避免上万张图刷屏。"""
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg, flush=True)


def _meta_field(row, key):
    """取 meta 字符串字段; 缺失 / NaN / 空串统一返回 ""。"""
    v = row.get(key, "")
    if v is None:
        return ""
    s = str(v).strip()
    return "" if not s or s.lower() == "nan" else s


def build_file_index(data_root):
    """数据集文件名索引：一次性递归扫描 data_root。"""
    by_rel_stem = {}
    by_name = {}
    for dirpath, _dirnames, filenames in os.walk(data_root):
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = p.relative_to(data_root)
            parts = rel.with_suffix("").parts
            key = "/".join(parts[-3:]).lower() if len(parts) >= 3 \
                else rel.with_suffix("").as_posix().lower()
            by_rel_stem.setdefault(key, p)
            by_name.setdefault(p.stem.lower(), []).append(p)
    return by_rel_stem, by_name


def resolve_image(row, data_root, index):
    """把 meta 行解析成实际图片路径。"""
    by_rel_stem, by_name = index
    subject = _meta_field(row, "Subject_id")
    study = _meta_field(row, "Study_id")
    dicom = _meta_field(row, "Dicom_id")
    stem = Path(dicom).stem if dicom else ""

    if subject and study and stem:
        p = by_rel_stem.get(f"{subject}/{study}/{stem}".lower())
        if p is not None:
            return p

    if stem:
        cands = by_name.get(stem.lower(), [])
        if len(cands) == 1:
            _warn_once(
                ("stem_fallback", dicom, str(cands[0])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"按文件名回退为 {str(cands[0])!r}",
            )
            return cands[0]
        if len(cands) > 1:
            _warn_once(
                ("stem_ambiguous", dicom, tuple(str(c) for c in cands[:5])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"且同名图有 {len(cands)} 张 {[str(c) for c in cands[:5]]}..., 拒绝回退",
            )

    return data_root / subject / study / f"{stem or '__missing__'}.jpg"


def read_one(path):
    """读 + 预处理单张图; 失败返回 None。cv2.imread 内部释放 GIL, 线程并行有效。"""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return preprocess(img)


def aggregate_study(probs, study_agg="mean"):
    """图级概率 (n_views, NUM_CLASSES) -> study 级 (NUM_CLASSES,)。"""
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")


def run_cost(model, rows, data_root, device, use_fp16,
             n_samples=100, warmup=5, seed=2026, study_agg="mean"):
    """cost 基准: 以 study 为单位, 从 meta 随机抽 n_samples + warmup 个 study,
    前 warmup 个预热(不计时), 后 n_samples 个逐个端到端计时（study 之间串行）。"""
    index = build_file_index(data_root)

    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            continue
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    rng = random.Random(seed)
    rng.shuffle(study_order)
    total = warmup + n_samples
    picked = []
    for sid in study_order:
        if len(picked) >= total:
            break
        items = [(i, resolve_image(rows[i], data_root, index))
                 for i in study_rows[sid]]
        items = [(i, p) for i, p in items if p.is_file()]
        if items:
            picked.append(items)
    warm_items = picked[:warmup]
    timed_items = picked[warmup:warmup + n_samples]

    def once(item):
        arrs, kept = [], []
        for i, path in item:
            arr = read_one(path)
            if arr is not None:
                arrs.append(arr)
                kept.append(i)
        if not arrs:
            return None, 0.0
        x = torch.from_numpy(np.stack(arrs))
        ti = time.perf_counter()
        probs = predict_batch(model, x, device, use_fp16,
                              meta_rows=[rows[i] for i in kept])
        study_prob = aggregate_study(probs, study_agg)
        return study_prob, time.perf_counter() - ti

    for item in warm_items:
        try:
            once(item)
        except Exception:
            pass

    times, infer_times, n_fail = [], [], 0
    for item in timed_items:
        t0 = time.perf_counter()
        try:
            result, infer_s = once(item)
            if result is None:
                n_fail += 1
                continue
        except Exception:
            n_fail += 1
            continue
        t2 = time.perf_counter()
        times.append((t2 - t0) * 1000.0)
        infer_times.append(infer_s * 1000.0)

    if not times:
        raise RuntimeError("cost 基准全部失败: 无一成 study 可用")
    return {
        "avg_cost": round(float(np.mean(times)), 3),
        "avg_cost_infer": round(float(np.mean(infer_times)), 3),
        "n_samples": len(times),
        "n_fail": n_fail,
        "warmup": warmup,
        "seed": seed,
        "metric": "ms, 单 study 端到端(多图合并一次前向+study 聚合), batch=1(study)",
    }


def run_prediction(model, rows, data_root, out_dir, device,
                   num_workers, batch_size, use_fp16,
                   gate_threshold=0.5, study_agg="mean",
                   write_gate=True, progress_every=2000):
    """阶段二全量预测: 以 study 为单位分批串行执行, 输出 submission.csv。"""
    n = len(rows)
    results = np.full((n, NUM_CLASSES), np.nan, dtype=np.float32)
    index = build_file_index(data_root)
    paths = [resolve_image(row, data_root, index) for row in rows]

    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            raise SystemExit(f"meta 第 {i + 2} 行 Study_id 为空, 无法生成提交文件")
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    n_missing, done = 0, 0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for b0 in range(0, len(study_order), batch_size):
            batch_studies = study_order[b0:b0 + batch_size]
            tasks = [(i, paths[i]) for sid in batch_studies for i in study_rows[sid]]

            futures = [(pool.submit(read_one, path), i) for i, path in tasks]
            batch_idx, batch_arr = [], []
            for fut, i in futures:
                try:
                    arr = fut.result()
                except Exception:
                    arr = None
                done += 1
                if arr is None:
                    n_missing += 1
                else:
                    batch_idx.append(i)
                    batch_arr.append(arr)
                if done % progress_every == 0 or done == n:
                    speed = done / max(time.perf_counter() - t_start, 1e-6)
                    print(f"[predict] {done}/{n} ({speed:.1f} 张/s)", flush=True)

            if batch_arr:
                x = torch.from_numpy(np.stack(batch_arr))
                probs = predict_batch(model, x, device, use_fp16,
                                      meta_rows=[rows[i] for i in batch_idx])
                for i, p in zip(batch_idx, probs):
                    results[i] = p

    n_nan = int(np.isnan(results).any(axis=1).sum())
    if n_nan:
        results = np.where(np.isnan(results), 0.5, results)
        print(f"[predict] {n_nan} 张不可读, 已按 0.5 中性概率兜底", flush=True)

    records = []
    for sid in study_order:
        probs = aggregate_study(results[study_rows[sid]], study_agg)
        for c in range(1, NUM_CLASSES + 1):
            records.append({"Study_id": sid, "Predict_class": c,
                            "Probability": float(probs[c - 1])})
    sub = pd.DataFrame(records, columns=["Study_id", "Predict_class", "Probability"])
    if write_gate and len(sub):
        sub["Gate"] = np.nan
        sub.loc[0, "Gate"] = float(gate_threshold)

    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[predict] 完成: {len(study_order)} 个 Study_id / {len(sub)} 行 "
          f"(每 study {NUM_CLASSES} 类), 读图失败 {n_missing}, 输出 {sub_path}", flush=True)
    return len(study_order)


def main():
    ap = argparse.ArgumentParser(description="决赛预测+耗时评测（人工智能·决赛）")
    ap.add_argument("--data_root", required=True, help="图片根目录绝对路径")
    ap.add_argument("--meta", required=True, help="元数据 csv 绝对路径（test_merge.csv）")
    ap.add_argument("--out_dir", required=True, help="输出目录绝对路径")
    ap.add_argument("--num_workers", type=int, default=4,
                    help="阶段二读图线程数（默认 4, 不建议修改）")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="阶段二每批并行处理的 study 数（默认 32, 不建议修改）")
    args = ap.parse_args()

    if args.num_workers < 1:
        raise SystemExit("--num_workers 必须 >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch_size 必须 >= 1")

    data_root = Path(args.data_root)
    meta_path = Path(args.meta)
    out_dir = Path(args.out_dir)
    for flag, p in (("--data_root", data_root), ("--meta", meta_path),
                    ("--out_dir", out_dir)):
        if not (p.is_absolute() or str(p).startswith(("/", "\\"))):
            raise SystemExit(
                f"{flag} 必须是本机绝对路径（当前为 {str(p)!r}）; "
                "占位符/相对路径都会受启动工作目录影响"
            )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = USE_FP16 and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = pd.read_csv(meta_path, encoding="utf-8-sig", dtype=str)
    required = ("Dicom_id", "Subject_id", "Study_id")
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise SystemExit(
            f"meta 缺少必需列 {missing}, 实际列: {list(meta.columns)}; "
            "人工智能赛道 meta 应为 test_merge.csv"
        )
    rows = meta.to_dict("records")
    n_study = meta["Study_id"].astype(str).str.strip().nunique()
    print(f"[init] device={device} fp16={use_fp16} num_workers={args.num_workers} "
          f"batch_size={args.batch_size} 图片数={len(rows)} Study数={n_study}", flush=True)

    t0 = time.perf_counter()
    model = load_model(device)
    model.eval()
    print(f"[init] 模型加载完成, 耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    cost = run_cost(model, rows, data_root, device, use_fp16,
                    n_samples=COST_STUDIES, warmup=COST_WARMUP, seed=COST_SEED,
                    study_agg=STUDY_AGG)
    (out_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost] avg_cost={cost['avg_cost']}ms "
          f"(其中推理+后处理 {cost['avg_cost_infer']}ms, n={cost['n_samples']}, 失败 {cost['n_fail']})", flush=True)

    run_prediction(model, rows, data_root, out_dir, device,
                   num_workers=args.num_workers, batch_size=args.batch_size,
                   use_fp16=use_fp16, gate_threshold=GATE_THRESHOLD,
                   study_agg=STUDY_AGG, write_gate=WRITE_GATE)

    print(f"[done] submission.csv 与 cost.json 已生成: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
