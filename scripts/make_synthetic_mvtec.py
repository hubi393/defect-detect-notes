"""生成一套与 MVTec AD 目录结构兼容的合成工业表面数据。

注意：这是占位数据，用于在没有下载 5GB MVTec AD 之前跑通基线全链路。
下载真实数据后，把 --data-root 指到真实 MVTec AD 目录即可，评估脚本无需改动。

目录结构：
    <data_root>/bottle_like/
        train/good/*.png
        test/good/*.png
        test/{scratch,spot,edge_chip}/*.png
        ground_truth/{scratch,spot,edge_chip}/*_mask.png
"""

import argparse
import os
import cv2
import numpy as np

SIZE = 256
CENTER = (128, 128)
RADIUS = 88
DEFECTS = ("scratch", "spot", "edge_chip")


def make_base_image(rng):
    """生成一张无缺陷的金属圆片图像，带随机光照、轻微平移与噪声。"""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dx, dy = rng.integers(-2, 3, size=2)
    cx, cy = CENTER[0] + dx, CENTER[1] + dy
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    theta = np.arctan2(yy - cy, xx - cx)

    # 背景：带缓慢光照渐变
    gain = rng.uniform(0.92, 1.08)
    grad = 6.0 * (xx / SIZE) + 4.0 * (yy / SIZE)
    bg = 36.0 + grad + rng.normal(0, 1.5, (SIZE, SIZE))
    img = np.stack([bg, bg, bg + 2.0], axis=-1)

    # 工件：拉丝纹理 + 环形高光
    brushed = 3.5 * np.sin(yy * 0.9 + rng.uniform(0, 6.28)) + 2.0 * np.sin(theta * 12)
    rim = 18.0 * np.exp(-((dist - RADIUS + 10) ** 2) / (2 * 7.0 ** 2))
    shade = 128.0 + 14.0 * (1 - dist / RADIUS) + brushed + rim
    surface = np.stack([shade, shade + 2.0, shade + 5.0], axis=-1)

    mask_obj = dist <= RADIUS
    img[mask_obj] = surface[mask_obj]
    img = img * gain + rng.normal(0, rng.uniform(3.0, 6.0), (SIZE, SIZE, 1))

    return np.clip(img, 0, 255).astype(np.uint8), dist, mask_obj


def add_defect(img, dist, mask_obj, kind, rng):
    """叠加指定类型缺陷，返回 (带缺陷图像, 像素级真值掩码)。"""
    gt = np.zeros((SIZE, SIZE), dtype=np.uint8)
    out = img.copy()
    strength = rng.uniform(0.45, 1.0)

    if kind == "scratch":
        ang = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(20, 55)
        r = rng.uniform(8, RADIUS - 12)
        x0, y0 = CENTER[0] + r * np.cos(ang), CENTER[1] + r * np.sin(ang)
        direction = ang + rng.uniform(-1.2, 1.2)
        x1, y1 = x0 + length * np.cos(direction), y0 + length * np.sin(direction)
        width = int(rng.integers(1, 4))
        delta = rng.choice([-1, 1]) * rng.uniform(35, 85) * strength

        cv2.line(out, (round(x0), round(y0)), (round(x1), round(y1)),
                 (delta, delta, delta), width, lineType=cv2.LINE_AA)
        cv2.line(gt, (round(x0), round(y0)), (round(x1), round(y1)), 255, width + 2)
        gt[~mask_obj] = 0

    elif kind == "spot":
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(6, RADIUS - 14)
        cx = round(CENTER[0] + r * np.cos(ang))
        cy = round(CENTER[1] + r * np.sin(ang))
        rx, ry = rng.uniform(4, 10), rng.uniform(4, 10)
        delta = rng.choice([-1, 1]) * rng.uniform(30, 75) * strength

        patch = out[max(0, cy - 15):cy + 16, max(0, cx - 15):cx + 16].astype(np.float32)
        py, px = np.mgrid[0:patch.shape[0], 0:patch.shape[1]]
        blob = np.exp(-(((px - (cx - max(0, cx - 15))) / rx) ** 2 +
                        ((py - (cy - max(0, cy - 15))) / ry) ** 2) / 2)
        patch += (blob * delta)[..., None]
        out[max(0, cy - 15):cy + 16, max(0, cx - 15):cx + 16] = np.clip(patch, 0, 255).astype(np.uint8)
        cv2.ellipse(gt, (cx, cy), (round(rx), round(ry)), 0, 0, 360, 255, -1)
        gt[~mask_obj] = 0

    elif kind == "edge_chip":
        ang = rng.uniform(0, 2 * np.pi)
        cx = round(CENTER[0] + RADIUS * np.cos(ang))
        cy = round(CENTER[1] + RADIUS * np.sin(ang))
        rx, ry = rng.uniform(8, 15), rng.uniform(6, 12)
        cv2.ellipse(gt, (int(cx), int(cy)), (int(round(rx)), int(round(ry))),
                    float(np.degrees(ang)), 0, 360, 255, -1)
        chip = gt > 0
        # 缺口露出暗背景
        bg_val = 36 + rng.uniform(-3, 3)
        out[chip] = rng.normal(bg_val, 2.0, (int(chip.sum()), 1))

    else:
        raise ValueError(f"未知缺陷类型: {kind}")

    return out, gt


def generate(data_root, n_train=40, n_good_test=20, n_defect_test=20, seed=20261224):
    rng = np.random.default_rng(seed)
    cat = os.path.join(data_root, "bottle_like")

    for sub in ("train/good", "test/good", "outputs"):
        os.makedirs(os.path.join(cat, sub), exist_ok=True)
    for kind in DEFECTS:
        os.makedirs(os.path.join(cat, "test", kind), exist_ok=True)
        os.makedirs(os.path.join(cat, "ground_truth", kind), exist_ok=True)

    for i in range(n_train):
        img, _, _ = make_base_image(rng)
        cv2.imwrite(os.path.join(cat, "train", "good", f"good_{i:03d}.png"), img)

    for i in range(n_good_test):
        img, _, _ = make_base_image(rng)
        cv2.imwrite(os.path.join(cat, "test", "good", f"good_{i:03d}.png"), img)

    for kind in DEFECTS:
        for i in range(n_defect_test):
            img, dist, mask_obj = make_base_image(rng)
            out, gt = add_defect(img, dist, mask_obj, kind, rng)
            stem = f"{kind}_{i:03d}"
            cv2.imwrite(os.path.join(cat, "test", kind, f"{stem}.png"), out)
            cv2.imwrite(os.path.join(cat, "ground_truth", kind, f"{stem}_mask.png"), gt)

    print(f"合成数据已生成：{cat}")
    print(f"  train/good={n_train}, test/good={n_good_test}, 每类缺陷={n_defect_test} x {len(DEFECTS)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="D:/Projects/defect-detect-notes/data/synthetic")
    args = p.parse_args()
    generate(args.data_root)
