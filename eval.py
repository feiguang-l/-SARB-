# -*- coding: utf-8 -*-
# 【文件名：eval.py】
"""eval.py —— 在完整标签验证集上计算 mAP、OP、OR、OF1、CP、CR、CF1。

用法：
    python eval.py --checkpoint checkpoints/best.pth \
        --image_dir data/coco/val2014 \
        --annotation data/coco/annotations/instances_val2014.json

指标定义（与 SARB / SSGRL 的常用实现一致）：
    mAP : 80 个类别 Average Precision 的均值（全点插值）
    OP / OR / OF1 : 将全部样本-类别对汇总后的 overall precision / recall / F1（阈值 0.5）
    CP / CR / CF1 : 先逐类计算再平均的 class-wise precision / recall / F1
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import fields
from typing import Dict, List, Tuple

import numpy as np

import torch
from torch.utils.data import DataLoader

from config import Config, COCO_CLASSES
from dataset import COCOPartialDataset
from model import build_model


# ============================================================================
# 指标实现
# ============================================================================
def compute_ap(scores: np.ndarray, targets: np.ndarray) -> float:
    """单个类别的 Average Precision（VOC2012 全点插值）。"""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    targets = (np.asarray(targets) > 0.5).astype(np.float64).ravel()
    n_pos = targets.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = targets[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / n_pos
    # 单调包络
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_metrics(scores: np.ndarray, targets: np.ndarray,
                    class_names: List[str] = None,
                    threshold: float = 0.5) -> Dict[str, object]:
    """计算全部指标；scores 为 sigmoid 概率，targets 为 0/1。"""
    scores = np.asarray(scores, dtype=np.float64)
    targets = (np.asarray(targets) > 0.5).astype(np.float64)
    if scores.shape != targets.shape:
        raise ValueError(f"score 与 target 形状不一致: {scores.shape} vs {targets.shape}")

    aps = np.array([compute_ap(scores[:, c], targets[:, c]) for c in range(scores.shape[1])])
    valid = ~np.isnan(aps)
    mAP = float(np.nanmean(aps)) if valid.any() else 0.0

    pred = (scores >= threshold).astype(np.float64)
    tp = (pred * targets).sum(axis=0)                    # Nc
    n_pred = pred.sum(axis=0)                            # Np
    n_gt = targets.sum(axis=0)                           # Ng

    # overall
    OP = float(tp.sum() / max(n_pred.sum(), 1e-12))
    OR = float(tp.sum() / max(n_gt.sum(), 1e-12))
    OF1 = float(2 * OP * OR / max(OP + OR, 1e-12))

    # class-wise：对测试集中有真值的所有类别取平均；预测数为 0 时该类别 precision 记为 0
    valid_c = n_gt > 0
    if valid_c.any():
        cp_c = np.where(n_pred[valid_c] > 0, tp[valid_c] / np.maximum(n_pred[valid_c], 1), 0.0)
        cr_c = tp[valid_c] / n_gt[valid_c]
        CP = float(cp_c.mean())
        CR = float(cr_c.mean())
        CF1 = float(2 * CP * CR / max(CP + CR, 1e-12))
    else:
        CP = CR = CF1 = 0.0

    result = {
        "mAP": mAP, "OP": OP, "OR": OR, "OF1": OF1,
        "CP": CP, "CR": CR, "CF1": CF1,
        "threshold": threshold,
        "num_samples": int(scores.shape[0]),
        "num_classes_with_gt": int(valid.sum()),
    }
    if class_names is not None:
        result["per_class_AP"] = {
            class_names[c]: (None if np.isnan(aps[c]) else float(aps[c]))
            for c in range(len(class_names))
        }
    return result


# ============================================================================
# 推理与评估
# ============================================================================
@torch.no_grad()
def predict_scores(model, loader, device, amp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (N, C) 的 sigmoid 概率与 0/1 真值。"""
    model.eval()
    all_scores, all_targets = [], []
    use_amp = bool(amp and device.type == "cuda")
    for batch_idx, batch in enumerate(loader):
        images, target = batch[1].to(device, non_blocking=True), batch[3].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)["logits"]
        scores = torch.sigmoid(logits.float()).cpu().numpy()
        all_scores.append(scores)
        all_targets.append((target.cpu().numpy() > 0.5).astype(np.float32))
    return np.concatenate(all_scores, axis=0), np.concatenate(all_targets, axis=0)


def load_checkpoint(path: str, device: torch.device, pretrained: bool = True):
    """载入 checkpoint，并重建训练时的模型结构配置。

    pretrained=True 时允许骨干从 ImageNet 权重初始化，避免仅保存新增模块的
    轻量权重在推理阶段拿到随机初始化的骨干。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    saved = ckpt.get("model_cfg", {})
    allowed = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in saved.items() if k in allowed})
    cfg.pretrained = bool(pretrained)
    model = build_model(cfg)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, cfg, ckpt


def evaluate(model, loader, device, amp: bool = True, verbose: bool = True) -> Dict[str, object]:
    scores, targets = predict_scores(model, loader, device, amp=amp)
    metrics = compute_metrics(scores, targets, COCO_CLASSES)
    if verbose:
        print("[Eval] mAP={mAP:.2f}  OP={OP:.2f}  OR={OR:.2f}  OF1={OF1:.2f}  "
              "CP={CP:.2f}  CR={CR:.2f}  CF1={CF1:.2f}".format(**metrics))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate SARB-Improved on COCO partial-label setting")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_dir", type=str, default=str(Config().val_image_dir))
    parser.add_argument("--annotation", type=str, default=str(Config().val_annotation))
    parser.add_argument("--batchSize", "--batch_size", dest="batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--maxImages", "--max_images", dest="max_images", type=int, default=0)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--save_json", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ckpt = load_checkpoint(args.checkpoint, device)
    dataset = COCOPartialDataset(
        image_dir=args.image_dir, ann_file=args.annotation, train=False,
        prob=1.0, image_size=cfg.image_size, num_classes=cfg.num_classes,
        max_images=args.max_images,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    metrics = evaluate(model, loader, device, amp=not args.no_amp)
    metrics["checkpoint"] = os.path.abspath(args.checkpoint)
    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"已保存指标到 {args.save_json}")


if __name__ == "__main__":
    main()
