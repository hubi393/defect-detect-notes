"""无依赖的异常检测评估指标（仅用 numpy）。

用于替代 sklearn，方便在没有额外依赖的机器上直接复现实验。
"""

import numpy as np


def auroc(y_true, y_score):
    """ROC 曲线下面积，基于 Mann-Whitney U 统计量，支持并列值平均秩。"""
    y_true = np.asarray(y_true, dtype=np.uint8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    assert len(y_true) == len(y_score), "标签与分数长度不一致"

    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    scores_sorted = y_score[order]
    labels_sorted = y_true[order]
    n = len(scores_sorted)

    # 连续浮点分数基本没有并列值，快路径直接给秩
    if np.all(np.diff(scores_sorted) != 0):
        sum_pos_ranks = np.arange(1, n + 1, dtype=np.float64)[labels_sorted == 1].sum()
    else:
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and scores_sorted[j] == scores_sorted[i]:
                j += 1
            ranks[i:j] = (i + 1 + j) / 2.0
            i = j
        sum_pos_ranks = ranks[labels_sorted == 1].sum()

    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_curve(y_true, y_score):
    """返回 (precision, recall, thresholds)，按分数从高到低遍历阈值。"""
    y_true = np.asarray(y_true, dtype=np.uint8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    order = np.argsort(-y_score, kind="mergesort")
    labels_sorted = y_true[order]
    scores_sorted = y_score[order]

    tps = np.cumsum(labels_sorted)
    fps = np.cumsum(1 - labels_sorted)
    precision = tps / np.arange(1, len(tps) + 1)
    recall = tps / max(int(labels_sorted.sum()), 1)

    # 只保留 recall 发生变化的关键点，画图更清爽；补 (recall=0, precision=1) 起点
    keep = np.r_[True, np.diff(recall) != 0]
    return (np.r_[1.0, precision[keep]], np.r_[0.0, recall[keep]],
            np.r_[np.inf, scores_sorted[keep]])


def average_precision(y_true, y_score):
    """PR 曲线下面积（梯形积分），即 AP。recall 单调递增，积分结果为正。"""
    precision, recall, _ = pr_curve(y_true, y_score)
    return float(np.trapz(precision, recall))


def best_f1(y_true, y_pred):
    """给定二值预测，计算精确率、召回率、F1 及其最优阈值（若提供分数）。"""
    y_true = np.asarray(y_true, dtype=np.uint8).ravel()
    y_pred = np.asarray(y_pred, dtype=np.uint8).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def best_threshold_by_f1(y_true, y_score, candidates=None):
    """在候选阈值中挑 F1 最高者；候选为空时用分数的分位点。"""
    y_true = np.asarray(y_true, dtype=np.uint8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    if candidates is None:
        candidates = np.unique(np.percentile(y_score, np.linspace(1, 99, 99)))

    best = None
    for thr in candidates:
        stat = best_f1(y_true, (y_score >= thr).astype(np.uint8))
        if best is None or stat["f1"] > best["f1"]:
            best = {"threshold": float(thr), **stat}
    return best
