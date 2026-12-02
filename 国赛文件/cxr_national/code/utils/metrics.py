import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def compute_study_metrics(y_true: np.ndarray, y_prob: np.ndarray, gate: float = 0.5):
    """
    Compute official national competition metrics at study level.
    y_true: (N_studies, 10) binary ground truth (columns 0..8 correspond to classes 1..9)
    y_prob: (N_studies, 10) predicted probabilities
    Class 10 (index 9) is excluded from metric computation per official rules.
    """
    aucs = []
    praucs = []
    per_class = {}

    for c in range(9):  # classes 1..9
        yt = y_true[:, c]
        yp = y_prob[:, c]
        pos = int(yt.sum())
        neg = len(yt) - pos
        if pos == 0 or neg == 0:
            per_class[c + 1] = {"auc": None, "pr_auc": None, "support": pos}
            continue
        auc = float(roc_auc_score(yt, yp))
        pr_auc = float(average_precision_score(yt, yp))
        aucs.append(auc)
        praucs.append(pr_auc)
        per_class[c + 1] = {"auc": auc, "pr_auc": pr_auc, "support": pos}

    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    macro_pr_auc = float(np.mean(praucs)) if praucs else 0.0
    main_score = 0.5 * macro_auc + 0.5 * macro_pr_auc

    # Support-weighted F1 over classes 1..9
    supports = np.array([y_true[:, c].sum() for c in range(9)], dtype=np.float64)
    total_support = float(supports.sum())
    weighted_f1 = 0.0
    if total_support > 0:
        for c in range(9):
            yt = y_true[:, c]
            yp_bin = (y_prob[:, c] >= gate).astype(np.int32)
            f1_c = float(f1_score(yt, yp_bin, zero_division=0))
            per_class[c + 1]["f1"] = f1_c
            weighted_f1 += (supports[c] / total_support) * f1_c

    return {
        "main_score": float(main_score),
        "macro_auc": macro_auc,
        "macro_pr_auc": macro_pr_auc,
        "support_weighted_f1": float(weighted_f1),
        "gate": float(gate),
        "per_class": per_class,
    }


def search_best_gate(y_true: np.ndarray, y_prob: np.ndarray):
    """Search global threshold maximizing support-weighted F1 on validation predictions."""
    best_gate = 0.5
    best_f1 = -1.0
    for g in np.arange(0.15, 0.86, 0.02):
        m = compute_study_metrics(y_true, y_prob, gate=float(round(g, 2)))
        if m["support_weighted_f1"] > best_f1:
            best_f1 = m["support_weighted_f1"]
            best_gate = float(round(g, 2))
    return best_gate, best_f1
