"""传统视觉基线：无缺陷均值模板差分 + 归一化 + 形态学后处理。

输入目录兼容 MVTec AD 标准布局：
    <data_root>/<category>/train/good/*.png
    <data_root>/<category>/test/good/*.png
    <data_root>/<category>/test/<defect_type>/*.png
    <data_root>/<category>/ground_truth/<defect_type>/*_mask.png

只用 numpy + opencv，无需训练，输出像素级 / 图像级指标、PR 曲线与难例可视化。
"""

import argparse
import glob
import json
import os
import time
import cv2
import numpy as np

from metrics import auroc, pr_curve, average_precision, best_f1, best_threshold_by_f1


def read_gray(path, size=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None and img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return img


def build_template(train_dir):
    """用无缺陷训练图估计像素均值与标准差。"""
    paths = sorted(glob.glob(os.path.join(train_dir, "*.png")))
    if not paths:
        raise RuntimeError(f"训练目录为空: {train_dir}")
    stack = np.stack([read_gray(p).astype(np.float32) for p in paths], axis=0)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    return mean, std, paths


class TemplateDiffDetector:
    def __init__(self, mean, std, sigma=2.0, eps=5.0, percentile=99.9,
                 illum_norm=False, align=False, roi=False):
        self.mean = mean
        self.std = std
        self.sigma = sigma
        self.eps = eps
        self.percentile = percentile
        self.illum_norm = illum_norm
        self.align = align
        self.roi = roi
        self.threshold = 0.0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.ref_centroid = self._centroid(mean.astype(np.uint8))
        # ROI = 工件前景 + 边缘容差带，覆盖边缘缺口同时屏蔽远处背景噪声
        if self.roi:
            _, fg = cv2.threshold(mean.astype(np.uint8), 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            self.roi_mask = (cv2.dilate(fg, band) > 0).astype(np.float32)

    @staticmethod
    def _centroid(img_gray):
        """用 Otsu 分割前景，返回质心 (x, y)。"""
        _, fg = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.moments(fg)
        if m["m00"] < 1:
            return np.array([img_gray.shape[1] / 2, img_gray.shape[0] / 2], dtype=np.float32)
        return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float32)

    def align_to_template(self, img_gray):
        """按前景质心做平移配准，消除工件位置抖动导致的边缘错位。"""
        c = self._centroid(img_gray)
        dx, dy = self.ref_centroid - c
        if abs(dx) > 8 or abs(dy) > 8:  # 异常图前景严重缺失时不做纠正
            return img_gray
        h, w = img_gray.shape
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img_gray, mat, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def normalize_illumination(self, img_gray):
        """对齐逐图亮度与对比度，抑制全局光照波动导致的误检。"""
        x = img_gray.astype(np.float32)
        delta = x.mean() - self.mean.mean()
        gain = np.clip(self.mean.std() / (x.std() + 1e-6), 0.85, 1.15)
        return (x - delta) * gain

    def score_map(self, img_gray):
        x = img_gray
        if self.align:
            x = self.align_to_template(x)
        x = self.normalize_illumination(x) if self.illum_norm else x.astype(np.float32)
        residual = np.abs(x - self.mean)
        z = residual / (self.std + self.eps)
        score = cv2.GaussianBlur(z, (0, 0), self.sigma)
        return score * self.roi_mask if self.roi else score

    def infer(self, img_gray):
        """返回 (异常分数图, 二值缺陷掩码, 图像级分数)。"""
        score = self.score_map(img_gray)
        raw = (score >= self.threshold).astype(np.uint8) * 255
        # 开运算去孤立噪点，闭运算补小孔
        cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self.kernel)
        image_score = float(np.percentile(score, 99.5))
        return score, cleaned, image_score

    def fit_threshold(self, mean, std, train_paths):
        """阈值只由训练图残差决定，不碰测试集。"""
        train_scores = np.concatenate([
            self.score_map(read_gray(p, mean.shape)).ravel() for p in train_paths
        ])
        self.threshold = float(np.percentile(train_scores, self.percentile))
        return self


def collect_samples(cat_dir, size):
    """读取所有测试图与对应真值，返回样本列表。"""
    samples = []
    good_paths = sorted(glob.glob(os.path.join(cat_dir, "test", "good", "*.png")))
    for p in good_paths:
        img = read_gray(p, size)
        gt = np.zeros(size, dtype=np.uint8)
        samples.append({"name": os.path.basename(p), "kind": "good", "img": img, "gt": gt, "label": 0})

    gt_root = os.path.join(cat_dir, "ground_truth")
    if not os.path.isdir(gt_root):
        return samples

    for defect_dir in sorted(os.listdir(gt_root)):
        test_dir = os.path.join(cat_dir, "test", defect_dir)
        if not os.path.isdir(test_dir):
            continue
        for p in sorted(glob.glob(os.path.join(test_dir, "*.png"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            mask_path = os.path.join(gt_root, defect_dir, stem + "_mask.png")
            if not os.path.isfile(mask_path):
                continue
            img = read_gray(p, size)
            gt = (read_gray(mask_path, size) > 127).astype(np.uint8)
            samples.append({"name": f"{defect_dir}/{stem}", "kind": defect_dir,
                            "img": img, "gt": gt, "label": 1})
    return samples


def draw_pr_curve(y_true, y_score, pix_auroc, pix_ap, out_path):
    precision, recall, _ = pr_curve(y_true, y_score)
    w, h = 620, 620
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    pad = 70
    cv2.rectangle(canvas, (pad, pad), (w - 30, h - pad), (60, 60, 60), 2)
    for k in range(5):
        t = k / 4
        x = int(pad + t * (w - 30 - pad))
        y = int(h - pad - t * (h - 2 * pad))
        cv2.line(canvas, (x, pad), (x, h - pad), (235, 235, 235), 1)
        cv2.line(canvas, (pad, y), (w - 30, y), (235, 235, 235), 1)
        cv2.putText(canvas, f"{t:.1f}", (x - 12, h - pad + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
        cv2.putText(canvas, f"{t:.1f}", (20, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

    pts = np.array([(int(pad + r * (w - 30 - pad)), int(h - pad - p * (h - 2 * pad)))
                    for p, r in zip(precision, recall)], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, (200, 90, 30), 2)
    cv2.putText(canvas, "PR Curve (pixel-level)", (pad, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    cv2.putText(canvas, f"AUROC={pix_auroc:.4f}   AP={pix_ap:.4f}", (pad, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.putText(canvas, "Recall", (w // 2, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
    cv2.imwrite(out_path, canvas)


def draw_worst_cases(samples, results, out_path, top_n=4):
    """把漏检最严重的缺陷样本 + 误检最严重的 good 样本拼成三联图。"""
    defects = [r for r in results if r["label"] == 1]
    goods = [r for r in results if r["label"] == 0]
    defects.sort(key=lambda r: -r["fn"])
    goods.sort(key=lambda r: -r["fp"])
    chosen = defects[:top_n - 1] + goods[:1]
    if not chosen:
        return

    h, w = chosen[0]["img"].shape
    scale = 260 / h
    tw, th = int(w * scale), 260
    canvas = np.full((th * len(chosen), tw * 3 + 20, 3), 255, dtype=np.uint8)

    for row, r in enumerate(chosen):
        y0 = row * th
        orig = cv2.cvtColor(cv2.resize(r["img"], (tw, th)), cv2.COLOR_GRAY2BGR)
        gt = cv2.cvtColor(cv2.resize(r["gt"] * 255, (tw, th)), cv2.COLOR_GRAY2BGR)
        pred = cv2.cvtColor(cv2.resize(r["pred"], (tw, th)), cv2.COLOR_GRAY2BGR)
        # 绿色=漏检(FN)，红色=误检(FP)
        overlay = orig.copy()
        fn_mask = (r["gt"] == 1) & (r["pred"] == 0)
        fp_mask = (r["gt"] == 0) & (r["pred"] > 0)
        ys, xs = np.where(fn_mask)
        for y, x in zip(ys, xs):
            yy, xx = int(y * scale), int(x * scale)
            if yy < th and xx < tw:
                overlay[yy, xx] = (0, 220, 0)
        ys, xs = np.where(fp_mask)
        for y, x in zip(ys, xs):
            yy, xx = int(y * scale), int(x * scale)
            if yy < th and xx < tw:
                overlay[yy, xx] = (0, 0, 240)

        canvas[y0:y0 + th, 0:tw] = orig
        canvas[y0:y0 + th, tw + 10:2 * tw + 10] = gt
        canvas[y0:y0 + th, 2 * tw + 20:3 * tw + 20] = overlay
        label = f"{r['name']}  FN={r['fn']} FP={r['fp']}"
        cv2.putText(canvas, label, (6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)

    cv2.imwrite(out_path, canvas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="D:/Projects/defect-detect-notes/data/synthetic")
    p.add_argument("--category", default="bottle_like")
    p.add_argument("--out-dir", default="D:/Projects/defect-detect-notes/outputs")
    p.add_argument("--illum-norm", action="store_true", help="启用逐图光照归一化（v2/v3）")
    p.add_argument("--align", action="store_true", help="启用前景质心平移配准（v3）")
    p.add_argument("--roi", action="store_true", help="启用工件 ROI 约束（v4）")
    p.add_argument("--tag", default="v1", help="输出文件后缀，如 v1 / v2 / v3 / v4")
    args = p.parse_args()

    cat_dir = os.path.join(args.data_root, args.category)
    os.makedirs(args.out_dir, exist_ok=True)
    mean, std, train_paths = build_template(os.path.join(cat_dir, "train", "good"))
    size = mean.shape
    detector = TemplateDiffDetector(mean, std, illum_norm=args.illum_norm,
                                    align=args.align, roi=args.roi)
    detector.fit_threshold(mean, std, train_paths)

    samples = collect_samples(cat_dir, size)
    if not samples:
        raise RuntimeError(f"没有读到测试样本: {cat_dir}")

    results = []
    times = []
    pix_y, pix_s, img_y, img_s = [], [], [], []

    for s in samples:
        t0 = time.perf_counter()
        score, pred, img_score = detector.infer(s["img"])
        times.append((time.perf_counter() - t0) * 1000)

        gt_bin = s["gt"].astype(np.uint8)
        pred_bin = (pred > 0).astype(np.uint8)
        stat = best_f1(gt_bin, pred_bin)
        results.append({**s, "score": score, "pred": pred, "image_score": img_score, **stat})

        pix_y.append(gt_bin.ravel())
        pix_s.append(score.ravel())
        img_y.append(s["label"])
        img_s.append(img_score)

    pix_y = np.concatenate(pix_y)
    pix_s = np.concatenate(pix_s)
    img_y = np.asarray(img_y)
    img_s = np.asarray(img_s)

    pix_auroc = auroc(pix_y, pix_s)
    pix_ap = average_precision(pix_y, pix_s)
    pix_best = best_threshold_by_f1(pix_y, pix_s)
    img_auroc = auroc(img_y, img_s)
    img_ap = average_precision(img_y, img_s)

    # 用像素级最优阈值统一二值化，汇总全局检出表现
    final_stats = [best_f1(r["gt"], (r["score"] >= pix_best["threshold"]).astype(np.uint8)) for r in results]
    tot_tp = sum(x["tp"] for x in final_stats)
    tot_fp = sum(x["fp"] for x in final_stats)
    tot_fn = sum(x["fn"] for x in final_stats)
    final_precision = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    final_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0

    metrics = {
        "variant": args.tag,
        "illum_norm": bool(args.illum_norm),
        "align": bool(args.align),
        "roi": bool(args.roi),
        "data_root": args.data_root,
        "category": args.category,
        "image_size": [int(size[0]), int(size[1])],
        "threshold": round(detector.threshold, 5),
        "n_train_good": len(train_paths),
        "n_test": len(samples),
        "n_defect": int(img_y.sum()),
        "pixel_auroc": round(pix_auroc, 5),
        "pixel_ap": round(pix_ap, 5),
        "pixel_best_f1": round(pix_best["f1"], 5),
        "pixel_best_threshold": round(pix_best["threshold"], 5),
        "image_auroc": round(img_auroc, 5),
        "image_ap": round(img_ap, 5),
        "mean_precision_at_best_thr": round(final_precision, 5),
        "mean_recall_at_best_thr": round(final_recall, 5),
        "avg_infer_ms": round(float(np.mean(times)), 3),
    }

    with open(os.path.join(args.out_dir, f"metrics_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    draw_pr_curve(pix_y, pix_s, pix_auroc, pix_ap, os.path.join(args.out_dir, f"pr_curve_{args.tag}.png"))
    draw_worst_cases(samples, results, os.path.join(args.out_dir, f"worst_cases_{args.tag}.png"))

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"可视化已保存：{args.out_dir}")


if __name__ == "__main__":
    main()
