#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_and_cost.py —— 决赛官方优化模板（人工智能·决赛）
【测试包版本】选手代码区已用内置轻量 demo 模型填充, 无需权重文件即可端到端运行。

接口约定:
    python code/predict_and_cost.py \
        --data_root <图片根目录绝对路径> \
        --meta      <test_merge.csv 绝对路径> \
        --out_dir   <输出目录绝对路径> \
        [--num_workers 4] [--batch_size 32]
    num_workers（默认 4）与 batch_size（默认 32）保持默认即可, 不建议修改。
    num_workers 为阶段二读图线程数; batch_size 为阶段二每批并行处理的 study 数。
    --data_root / --meta / --out_dir 为必填参数, 须传本机真实绝对路径, 避免受启动工作目录影响。
    图片路径为 <data_root>/<Subject_id>/<Study_id>/<Dicom_id>.jpg。

产出（流水线依赖，勿改文件名/字段名）:
    output/submission.csv  列: Study_id, Predict_class（1-10, 每个 Study 固定 10 行）,
                              Probability（阳性概率, 0~1 连续值）,
                              Gate（全局 F1 阈值, 合并单元格, 仅首行有值）
    output/cost.json       字段: avg_cost（毫秒, 流水线据此判 >100ms 报错）

元数据:
    meta 每行一张图, 至少含 Dicom_id / Subject_id / Study_id 三列; ViewPosition /
    PatientOrientation / Rows / Columns 等其他列原样保留, 通过 predict_batch 的
    可选参数 meta_rows 按行提供（默认 None, 不需要可忽略; 字段值均为字符串）。

口径说明:
    阶段一 cost 基准: 以 study 为单位, batch=1 串行执行（一次一个 study）; 一个
    study 的多张图合并成一个 batch, 复用 predict_batch 一次前向（多图并行）, 最后
    按 study 聚合, 整个 study 算一个样本。avg_cost = 单个 study
    "读图 + 预处理 + 推理 + 后处理(study 聚合)"端到端耗时; 随机抽 105 个 study,
    前 5 个预热(不计时), 后 100 个计时; 剔除没有可读图片的 study。
    阶段二 全量预测: 多个 study 分批串行执行, batch_size 为每批并行处理的 study 数;
    批内所有 study 的图片一次前向, 再按 study 聚合。
    后处理（概率校准、TTA 融合、裁剪等）请写在 predict_batch 内 model(...) 之后,
    会自动计入该口径; 模板不另设独立的 postprocess 接口。
    固定配置（fp16、Gate 阈值、聚合方式、cost study 数/预热数/抽样种子）写死在
    脚本顶部, 不从命令行传入。
"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ======================================================================
# 固定配置（写死, 不从命令行传入; 需要调整时直接改这里）
# ======================================================================
USE_FP16 = True          # CUDA 上启用 fp16 混合精度; CPU 自动退化为 fp32
NUM_CLASSES = 10         # 多标签类别数（1-10）; 第 10 类不参与评分但必须提交
GATE_THRESHOLD = 0.5     # 全局 F1 二值化阈值, 写入 Gate 列首行
STUDY_AGG = "mean"       # study 级多图聚合方式: "mean"（均值, 推荐）或 "max"（取最大）
WRITE_GATE = True        # 是否输出 Gate 列; 判分脚本支持该列, 不需要时置 False
COST_STUDIES = 100       # 阶段一正式计时 study 数（batch=1 串行, study 内多图合并一次前向）
COST_WARMUP = 5          # 阶段一预热 study 数（不计时）
COST_SEED = 2026         # 阶段一抽样随机种子

# ======================================================================
# 选手代码区（正式包由选手实现; 本测试包用内置 demo 模型填充）
# 需要替换的接口: load_model / preprocess / predict_batch。
# predict_batch 的可选参数 meta_rows 会逐行传入 meta 原始字段（如 ViewPosition）,
# 默认 None。后处理（概率校准、TTA 融合等）写在 predict_batch 内 model(...) 之后,
# 与读图/预处理/推理一起计入 avg_cost 端到端口径。
# ======================================================================

class CXRDemoNet(nn.Module):
    """内置轻量 demo 网络（10 类多标签 sigmoid, ~0.02M 参数, 固定随机权重,
    推理仅 ~2ms）。仅用于验证评测流水线全链路, 预测分数无业务意义
    （随机权重, 各类 AUC≈0.5）。正式包请替换为训练好的多标签模型。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def load_model(device):
    """加载模型并返回 torch.nn.Module（输出 (B, NUM_CLASSES) 多标签 logits）。
    整个脚本只调用一次, cost 与全量预测共用同一模型对象, 不要在这里计时。"""
    torch.manual_seed(2026)
    model = CXRDemoNet()
    return model.to(device).eval()


def preprocess(img_bgr):
    """单张图预处理: cv2 读出的 BGR ndarray -> (3, H, W) float32 numpy。
    在读图线程中执行（CPU, 不要碰 CUDA）; 逻辑必须与训练时一致。"""
    img = cv2.resize(img_bgr, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)


def predict_batch(model, batch, device, use_fp16, meta_rows=None):
    """对一个 batch 推理（含后处理）。batch: (B, 3, H, W) float32 CPU 张量。
    B 是本次前向的图片数:
      - cost 计时: 1 个样本 = 1 个 study; 该 study 的 n 张图合并成 (n, 3, H, W)
        调一次本函数, 此时 B=n（n 可能大于 1）, 但平均耗时按 study 计;
      - 全量预测: 每批最多 batch_size 个 study, 其全部图片堆成 (B, 3, H, W)
        一次前向, 此时 B = 本批 study 的图片总数。
    meta_rows: 可选, 与 batch 逐行对齐的 list[dict], 含 Dicom_id/Subject_id/Study_id/
               ViewPosition 等 meta 原始字段; 默认 None。字段值均为字符串
               （meta 按 dtype=str 读取）, 需要数值请自行转换。
               例: view = meta_rows[i].get("ViewPosition") if meta_rows else None
    返回 (B, NUM_CLASSES) 的 float32 numpy 数组, 第 c 列为类别 c+1 的阳性概率,
    取值 [0, 1]。概率校准、TTA 融合等后处理也写在这里, 会计入 cost 端到端口径。"""
    with torch.inference_mode():
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
            logits = model(batch.to(device, non_blocking=True))
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    logits = logits.float()
    if logits.dim() == 1:
        logits = logits.unsqueeze(-1)
    if logits.shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"模型输出应为 (B, {NUM_CLASSES}) 的多标签 logits, "
            f"实际形状 {tuple(logits.shape)}"
        )
    # 多标签各类独立 sigmoid, 不做 softmax
    prob = torch.sigmoid(logits)
    # 后处理（概率校准 / TTA 融合等）加在 return 之前, 会计入 avg_cost 口径
    return prob.float().cpu().numpy()


# ======================================================================
# 以下为官方框架代码, 选手一般无需修改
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
    """数据集文件名索引：一次性递归扫描 data_root。
    返回 (相对路径末三段索引, 文件名主干索引):
      - by_rel_stem: {"subject/study/dicom主干"(小写): 实际 Path}
        取末三段是为了兼容 data_root 下多一层子目录（如 test_merge/）的结构;
      - by_name:     {"文件名主干"(小写): [实际 Path, ...]}
    只收录图片扩展名, 忽略脚本/CSV 等其他文件。"""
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
    """把 meta 行解析成实际图片路径。
    依次尝试: Subject_id/Study_id/Dicom_id 相对路径（末三段匹配） ->
              文件名主干唯一命中（兜底, 会打印警告） -> 拼预期路径（读图失败时兜底中性概率）。
    按文件名回退可能把预测错配到别的图上, 因此一旦启用就打印警告; 同名有歧义时拒绝回退。"""
    by_rel_stem, by_name = index
    subject = _meta_field(row, "Subject_id")
    study = _meta_field(row, "Study_id")
    dicom = _meta_field(row, "Dicom_id")
    stem = Path(dicom).stem if dicom else ""

    # 1) 精确相对路径: <Subject_id>/<Study_id>/<Dicom_id>
    if subject and study and stem:
        p = by_rel_stem.get(f"{subject}/{study}/{stem}".lower())
        if p is not None:
            return p

    # 2) 文件名主干（Dicom_id）唯一命中时兜底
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

    # 3) 预期路径（不存在时读图返回 None, 由调用方按中性概率兜底）
    return data_root / subject / study / f"{stem or '__missing__'}.jpg"


def read_one(path):
    """读 + 预处理单张图; 失败返回 None。cv2.imread 内部释放 GIL, 线程并行有效。"""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return preprocess(img)


def aggregate_study(probs, study_agg="mean"):
    """图级概率 (n_views, NUM_CLASSES) -> study 级 (NUM_CLASSES,)。
    study_agg: "mean"（均值, 推荐）或 "max"（取最大）。"""
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")


def run_cost(model, rows, data_root, device, use_fp16,
             n_samples=100, warmup=5, seed=2026, study_agg="mean"):
    """cost 基准: 以 study 为单位, 从 meta 随机抽 n_samples + warmup 个 study,
    前 warmup 个预热(不计时), 后 n_samples 个逐个端到端计时（study 之间串行）。
    一个 study 的全部图片合并成一个 batch, 复用 predict_batch 一次前向（多图并行）,
    再按 study 聚合, 返回 cost.json 内容。"""
    index = build_file_index(data_root)

    # 按 Study_id 分组（保留 meta 中出现顺序）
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
    for sid in study_order:                  # 顺序补抽, 跳过没有可用图片的 study
        if len(picked) >= total:
            break
        items = [(i, resolve_image(rows[i], data_root, index))
                 for i in study_rows[sid]]
        items = [(i, p) for i, p in items if p.is_file()]
        if items:
            picked.append(items)
    warm_items = picked[:warmup]             # 前 warmup 个 study: 只预热, 不计时
    timed_items = picked[warmup:warmup + n_samples]  # 后 n_samples 个 study: 正式计时

    def once(item):
        """一个 study 的端到端处理: 读入其全部图片并合并成一个 batch,
        复用 predict_batch 一次前向（多图并行）, 再按 study 聚合。"""
        arrs, kept = [], []
        for i, path in item:
            arr = read_one(path)
            if arr is not None:
                arrs.append(arr)
                kept.append(i)
        if not arrs:
            return None, 0.0
        x = torch.from_numpy(np.stack(arrs))     # (该 study 图片数, 3, H, W)
        ti = time.perf_counter()
        probs = predict_batch(model, x, device, use_fp16,
                              meta_rows=[rows[i] for i in kept])
        study_prob = aggregate_study(probs, study_agg)
        return study_prob, time.perf_counter() - ti

    for item in warm_items:                  # warmup 不计时（首帧含 CUDA 初始化）
        try:
            once(item)
        except Exception:
            pass

    times, infer_times, n_fail = [], [], 0
    for item in timed_items:                 # 端到端: 读图+预处理 → 一次合并前向+study 聚合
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
        "avg_cost": round(float(np.mean(times)), 3),          # 流水线只认这个字段
        "avg_cost_infer": round(float(np.mean(infer_times)), 3),  # 一次合并前向+聚合
        "n_samples": len(times),                              # 计时样本数（study 数）
        "n_fail": n_fail,
        "warmup": warmup,
        "seed": seed,
        "metric": "ms, 单 study 端到端(多图合并一次前向+study 聚合), batch=1(study)",
    }


def run_prediction(model, rows, data_root, out_dir, device,
                   num_workers, batch_size, use_fp16,
                   gate_threshold=0.5, study_agg="mean",
                   write_gate=True, progress_every=2000):
    """阶段二全量预测: 以 study 为单位分批串行执行, batch_size 为每批并行处理的
    study 数。批内用 num_workers 个线程并行读图/预处理, 本批所有 study 的全部图片
    一次前向, 再按 Study_id 聚合, 输出 submission.csv
    （长表: Study_id / Predict_class / Probability / Gate, 每个 study 10 行）。"""
    n = len(rows)
    results = np.full((n, NUM_CLASSES), np.nan, dtype=np.float32)  # 逐图概率, 按索引回填
    index = build_file_index(data_root)
    paths = [resolve_image(row, data_root, index) for row in rows]

    # 按 Study_id 分组（保留 meta 中出现顺序）, study 是阶段二的分批单位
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
        # 每批 batch_size 个 study; 批与批之间串行, 批内 study 并行处理
        for b0 in range(0, len(study_order), batch_size):
            batch_studies = study_order[b0:b0 + batch_size]
            tasks = [(i, paths[i]) for sid in batch_studies for i in study_rows[sid]]

            # 批内并行读图+预处理（futures 按任务顺序消费, 结果与索引一一对应）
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

            # 本批所有 study 的图片合成一个 batch 前向, 回填逐图概率
            if batch_arr:
                x = torch.from_numpy(np.stack(batch_arr))
                probs = predict_batch(model, x, device, use_fp16,
                                      meta_rows=[rows[i] for i in batch_idx])
                for i, p in zip(batch_idx, probs):
                    results[i] = p

    n_nan = int(np.isnan(results).any(axis=1).sum())
    if n_nan:
        results = np.where(np.isnan(results), 0.5, results)  # 兜底: 不可读图给中性概率
        print(f"[predict] {n_nan} 张不可读, 已按 0.5 中性概率兜底", flush=True)

    # ---------------- study 级聚合 + 长表输出 ----------------
    records = []
    for sid in study_order:
        probs = aggregate_study(results[study_rows[sid]], study_agg)  # (NUM_CLASSES,)
        for c in range(1, NUM_CLASSES + 1):
            records.append({"Study_id": sid, "Predict_class": c,
                            "Probability": float(probs[c - 1])})
    sub = pd.DataFrame(records, columns=["Study_id", "Predict_class", "Probability"])
    if write_gate and len(sub):
        # Gate 为全局阈值（合并单元格风格）: 仅首行有值, 其余留空
        sub["Gate"] = np.nan
        sub.loc[0, "Gate"] = float(gate_threshold)

    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[predict] 完成: {len(study_order)} 个 Study_id / {len(sub)} 行 "
          f"(每 study {NUM_CLASSES} 类), 读图失败 {n_missing}, 输出 {sub_path}", flush=True)
    return len(study_order)


def main():
    ap = argparse.ArgumentParser(description="决赛预测+耗时评测（人工智能·决赛）")
    ap.add_argument("--data_root", required=True,
                    help="图片根目录绝对路径")
    ap.add_argument("--meta", required=True,
                    help="元数据 csv 绝对路径（test_merge.csv）")
    ap.add_argument("--out_dir", required=True, help="输出目录绝对路径")
    # num_workers / batch_size 均有默认值, 一般无需传入, 不建议修改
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
        # 兼容 POSIX 绝对路径（如 /data/...）与 Windows 盘符路径（如 D:\...）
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

    # utf-8-sig 兼容 Excel 导出的 BOM; dtype=str 防止纯数字 ID 被推断成 int 丢前导零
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

    # 阶段一: cost 基准（与全量预测共用模型）
    cost = run_cost(model, rows, data_root, device, use_fp16,
                    n_samples=COST_STUDIES, warmup=COST_WARMUP, seed=COST_SEED,
                    study_agg=STUDY_AGG)
    (out_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost] avg_cost={cost['avg_cost']}ms "
          f"(其中推理+后处理 {cost['avg_cost_infer']}ms, n={cost['n_samples']}, 失败 {cost['n_fail']})", flush=True)

    # 阶段二: 全量预测
    run_prediction(model, rows, data_root, out_dir, device,
                   num_workers=args.num_workers, batch_size=args.batch_size,
                   use_fp16=use_fp16, gate_threshold=GATE_THRESHOLD,
                   study_agg=STUDY_AGG, write_gate=WRITE_GATE)

    print(f"[done] submission.csv 与 cost.json 已生成: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
