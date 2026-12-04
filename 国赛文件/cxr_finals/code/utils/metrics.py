"""国赛官方评估指标、全局单一阈值 Gate 搜索、单折温度校准与 OOF 融合权重搜索。

严格遵循《人工智能挑战赛国赛（决赛）》口径：
- 主指标 = 0.5 * Macro-AUC + 0.5 * Macro-PR-AUC（仅评 1~9 类，第 10 类不参与计算）；
- 无正例或全正例类别直接跳过（分子分母均不计入）；
- PR-AUC 使用 sklearn.metrics.average_precision_score（非插值 AP）；
- 副指标 = 1~9 类 support-weighted-F1，全局单一阈值 Gate。
"""

import numpy as np

try:
    from sklearn.metrics import average_precision_score as _sk_ap
    from sklearn.metrics import roc_auc_score as _sk_auc
except ImportError:
    _sk_ap = None
    _sk_auc = None

EVAL_CLASS_NUM = 9


def _binary_auc_numpy(y_true, y_prob):
    y = (np.asarray(y_true) > 0.5).astype(np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos = int(y.sum())
    neg = len(y) - pos
    order = np.argsort(p, kind="stable")
    values = p[order]
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    _, starts, counts = np.unique(values, return_index=True, return_counts=True)
    for start, count in zip(starts, counts):
        if count > 1:
            ranks[start : start + count] = (2 * start + count + 1) / 2.0
    pos_rank = ranks[y[order] == 1].sum()
    return float((pos_rank - pos * (pos + 1) / 2.0) / (pos * neg))


def _binary_ap_numpy(y_true, y_prob):
    y = (np.asarray(y_true) > 0.5).astype(np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    total_pos = int(y.sum())
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    distinct = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    precisions = tps / (tps + fps)
    recalls = tps / total_pos
    recalls_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recalls_prev) * precisions))


def compute_macro_auc(y_true, y_prob, eval_classes=EVAL_CLASS_NUM):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    num_cols = min(eval_classes, y_true.shape[1])
    per_class, valid = [], []
    for col in range(num_cols):
        y = (y_true[:, col] > 0.5).astype(np.int64)
        p = y_prob[:, col]
        pos = int(y.sum())
        if pos == 0 or pos == len(y):
            per_class.append(None)
            continue
        score = float(_sk_auc(y, p)) if _sk_auc is not None else _binary_auc_numpy(y, p)
        per_class.append(score)
        valid.append(score)
    if not valid:
        raise ValueError("所有评测类别均缺少正例或负例，无法计算 Macro-AUC")
    return float(np.mean(valid)), per_class


def compute_macro_pr_auc(y_true, y_prob, eval_classes=EVAL_CLASS_NUM):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    num_cols = min(eval_classes, y_true.shape[1])
    per_class, valid = [], []
    for col in range(num_cols):
        y = (y_true[:, col] > 0.5).astype(np.int64)
        p = y_prob[:, col]
        pos = int(y.sum())
        if pos == 0 or pos == len(y):
            per_class.append(None)
            continue
        score = float(_sk_ap(y, p)) if _sk_ap is not None else _binary_ap_numpy(y, p)
        per_class.append(score)
        valid.append(score)
    if not valid:
        raise ValueError("所有评测类别均缺少正例或负例，无法计算 Macro-PR-AUC")
    return float(np.mean(valid)), per_class


def compute_support_weighted_f1(y_true, y_prob, gate=0.5, eval_classes=EVAL_CLASS_NUM):
    y_true = (np.asarray(y_true)[:, :eval_classes] > 0.5).astype(np.int64)
    y_pred = (np.asarray(y_prob)[:, :eval_classes] >= float(gate)).astype(np.int64)
    supports = y_true.sum(axis=0).astype(np.float64)
    n_total = float(supports.sum())
    per_class = []
    weighted = 0.0
    for col in range(y_true.shape[1]):
        tp = int(((y_true[:, col] == 1) & (y_pred[:, col] == 1)).sum())
        fp = int(((y_true[:, col] == 0) & (y_pred[:, col] == 1)).sum())
        fn = int(((y_true[:, col] == 1) & (y_pred[:, col] == 0)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class.append(f1)
        if n_total > 0:
            weighted += (supports[col] / n_total) * f1
    return float(weighted), per_class


def evaluate_finals_metrics(y_true, y_prob, gate=0.5, eval_classes=EVAL_CLASS_NUM):
    macro_auc, per_auc = compute_macro_auc(y_true, y_prob, eval_classes=eval_classes)
    macro_pr_auc, per_ap = compute_macro_pr_auc(y_true, y_prob, eval_classes=eval_classes)
    weighted_f1, per_f1 = compute_support_weighted_f1(
        y_true, y_prob, gate=gate, eval_classes=eval_classes
    )
    return {
        "main_score": float(0.5 * macro_auc + 0.5 * macro_pr_auc),
        "macro_auc": float(macro_auc),
        "macro_pr_auc": float(macro_pr_auc),
        "weighted_f1": float(weighted_f1),
        "gate": float(gate),
        "per_class_auc": per_auc,
        "per_class_ap": per_ap,
        "per_class_f1": per_f1,
    }


def search_best_gate(y_true, y_prob, low=0.05, high=0.95, step=0.005, eval_classes=EVAL_CLASS_NUM):
    """仅在隔离验证集或 OOF 预测上搜索最优全局单一阈值 Gate。"""
    grid = np.arange(low, high + 1e-9, step, dtype=np.float64)
    best_gate, best_f1 = 0.5, -1.0
    for gate in grid:
        f1, _ = compute_support_weighted_f1(y_true, y_prob, gate=float(gate), eval_classes=eval_classes)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_gate = float(round(gate, 4))
    return best_gate, float(best_f1)


def fit_temperature_scaling(y_true, logits, eval_classes=EVAL_CLASS_NUM):
    """仅在对应折隔离验证集上拟合单一正标量温度 T（最小化 1~9 类 BCE），严禁用于测试集。"""
    y = (np.asarray(y_true, dtype=np.float64)[:, :eval_classes] > 0.5).astype(np.float64)
    z = np.asarray(logits, dtype=np.float64)[:, :eval_classes]
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 2.5, 201):
        scaled = np.clip(z / t, -40.0, 40.0)
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        nll = float(loss.mean())
        if nll < best_nll:
            best_nll = nll
            best_t = float(round(t, 4))
    return best_t, best_nll


def search_ensemble_weights(y_true, arr_list, n_trials=400, seed=2026, agg="prob_mean"):
    """在严格 OOF 预测上搜索最大化国赛主指标 (0.5*AUC + 0.5*PR-AUC) 的非负归一化融合权重。"""
    k = len(arr_list)
    def _to_prob(x):
        if agg == "logit_mean":
            x = np.clip(x, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-x))
        return x

    if k == 1:
        m = evaluate_finals_metrics(y_true, _to_prob(arr_list[0]))
        return [1.0], m["main_score"]

    # 候选包含等权、单模型、两两等权、2 模型精网格及随机 Dirichlet 采样
    candidates = [np.ones(k, dtype=np.float64) / k]
    for i in range(k):
        e = np.zeros(k, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)
    if k == 2:
        for w0 in np.linspace(0.05, 0.95, 37):
            candidates.append(np.array([w0, 1.0 - w0], dtype=np.float64))
    else:
        rng = np.random.default_rng(seed)
        for _ in range(n_trials):
            w = rng.dirichlet(np.ones(k, dtype=np.float64))
            candidates.append(w)

    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in arr_list], axis=0)  # (K, N, 10)
    best_w = candidates[0]
    best_score = -1.0
    for w in candidates:
        blended = _to_prob(np.tensordot(w, stacked, axes=(0, 0)))
        score = evaluate_finals_metrics(y_true, blended)["main_score"]
        if score > best_score + 1e-12:
            best_score = score
            best_w = w
    best_w = (best_w / best_w.sum()).tolist()
    return [round(float(x), 4) for x in best_w], float(best_score)
