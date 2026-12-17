# -*- coding: utf-8 -*-
# 【文件名：demo_infer.py】
"""demo_infer.py —— 单张图像的多标签推理与可视化（不含任何视频生成逻辑）。

用法：
    python demo_infer.py --image examples/demo.jpg \
        --checkpoint checkpoints/best.pth --output outputs/demo_result.png

输出：
    一张 PNG 可视化图：左侧为输入图像，右侧为 Top-K 预测类别、置信度数值与条形图。
"""
from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn.functional as F
from torchvision import transforms

from config import COCO_CLASSES, COCO_CLASSES_ZH
from eval import load_checkpoint


def _pick_font(size: int, bold: bool = False):
    """跨平台中文字体回退；找不到中文字体时退回默认字体（只影响显示，不影响推理）。"""
    candidates = []
    if bold:
        candidates += [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    candidates += [
        r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


@torch.no_grad()
def infer_image(model, image_path: str, image_size: int, device: torch.device,
                topk: int = 5) -> List[Tuple[int, float]]:
    """返回按置信度降序排列的 (类别下标, 概率) 列表。"""
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    tensor = tfm(image).unsqueeze(0).to(device)
    model.eval()
    logits = model(tensor)["logits"][0]
    probs = torch.sigmoid(logits).float().cpu().numpy()
    order = np.argsort(-probs)[:topk]
    return [(int(i), float(probs[i])) for i in order]


def render_result(image_path: str, predictions: List[Tuple[int, float]],
                  output_path: str, image_size: int = 448) -> None:
    """把输入图像与预测结果画到一张 1600×900 的图卡中。"""
    W, H = 1600, 900
    canvas = Image.new("RGB", (W, H), (247, 249, 252))
    draw = ImageDraw.Draw(canvas)

    # ---------- 左侧：输入图像 ----------
    left_x, left_y, left_w, left_h = 48, 132, 900, 700
    draw.rounded_rectangle([left_x - 12, left_y - 12, left_x + left_w + 12, left_y + left_h + 12],
                           radius=18, fill=(255, 255, 255), outline=(219, 226, 236), width=2)
    src = Image.open(image_path).convert("RGB")
    src.thumbnail((left_w, left_h), Image.Resampling.LANCZOS)
    ox = left_x + (left_w - src.width) // 2
    oy = left_y + (left_h - src.height) // 2
    canvas.paste(src, (ox, oy))

    # ---------- 右侧：结果面板 ----------
    rx, ry, rw, rh = 1000, 132, 552, 700
    draw.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=18, fill=(255, 255, 255),
                           outline=(219, 226, 236), width=2)
    f_title = _pick_font(36, bold=True)
    f_sub = _pick_font(22)
    f_label = _pick_font(26, bold=True)
    f_small = _pick_font(20)
    f_big = _pick_font(54, bold=True)

    draw.text((48, 34), "多标签图像识别 · 推理结果", font=f_title, fill=(20, 34, 58))
    draw.text((48, 86), f"Backbone: SARB-Improved  |  Input: {image_size}×{image_size}  |  Sigmoid 多标签输出",
              font=f_sub, fill=(92, 108, 130))

    draw.text((rx + 32, ry + 28), f"Top-{len(predictions)} 候选类别", font=f_label, fill=(20, 34, 58))
    draw.text((rx + 32, ry + 68), "置信度 (0~1)", font=f_small, fill=(120, 136, 158))

    bar_x = rx + 32
    bar_w = rw - 64
    y = ry + 118
    accent = [(37, 99, 235), (14, 165, 233), (16, 185, 129), (245, 158, 11), (239, 68, 68)]
    for rank, (idx, prob) in enumerate(predictions):
        en = COCO_CLASSES[idx]
        zh = COCO_CLASSES_ZH[idx]
        color = accent[rank % len(accent)]
        draw.text((bar_x, y), f"{rank + 1}. {zh}", font=f_label, fill=(24, 38, 60))
        # 英文名 + 分数
        score_text = f"{prob:.3f}"
        draw.text((bar_x + 220, y + 2), en, font=f_small, fill=(100, 116, 139))
        tw = draw.textlength(score_text, font=f_label)
        draw.text((bar_x + bar_w - tw, y), score_text, font=f_label, fill=color)

        # 底条 + 前景条
        by = y + 44
        draw.rounded_rectangle([bar_x, by, bar_x + bar_w, by + 18], radius=9, fill=(232, 238, 247))
        fw = max(6, int(bar_w * max(0.0, min(1.0, prob))))
        draw.rounded_rectangle([bar_x, by, bar_x + fw, by + 18], radius=9, fill=color)
        y += 104

    # ---------- 底部汇总 ----------
    top_labels = " / ".join(f"{COCO_CLASSES[i]}" for i, _ in predictions[:3])
    draw.rounded_rectangle([48, 842, W - 48, 882], radius=10, fill=(234, 242, 255))
    draw.text((66, 848), f"Predicted candidates:  {top_labels}     |     Sigmoid 独立概率     |     top-k = {len(predictions)}",
              font=f_small, fill=(30, 64, 120))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    canvas.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser(description="Single-image inference for SARB-Improved")
    parser.add_argument("--image", type=str, required=True, help="输入测试图片路径")
    parser.add_argument("--checkpoint", type=str, required=True, help="训练好的 .pth 权重")
    parser.add_argument("--output", type=str, default="outputs/demo_result.png", help="可视化图片输出路径")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    predictions = infer_image(model, args.image, cfg.image_size, device, topk=args.topk)
    render_result(args.image, predictions, args.output, image_size=cfg.image_size)

    print("Top-%d predictions:" % args.topk)
    for rank, (idx, prob) in enumerate(predictions, 1):
        print(f"  {rank}. {COCO_CLASSES[idx]} ({COCO_CLASSES_ZH[idx]}): {prob:.4f}")
    print(f"可视化结果已保存到: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
