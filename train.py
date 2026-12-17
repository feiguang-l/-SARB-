# -*- coding: utf-8 -*-
# 【文件名：train.py】
"""train.py —— 改进 SARB 的训练主脚本。

默认对应论文设置：MS-COCO 2014，已知标签比例 50%，ResNet-101，448×448，
20 epochs，从第 5 个 epoch 启用 ILRB / PLRB，每 5 个 epoch 用 GMM 重估类别原型。

示例：
    python train.py --prob 0.5 --prototypeNum 10

小显存调试：
    python train.py --prob 0.5 --prototypeNum 10 --backbone resnet50 \
        --batchSize 4 --imageSize 320 --epochs 2 --max_train_images 64 --max_val_images 32
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from dataset import COCOPartialDataset, compute_cooccurrence
from loss import PartialBCELoss, PartialSupConLoss
from model import SARBImproved, build_model
from eval import evaluate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


# ============================================================================
# 命令行参数
# ============================================================================
def parse_args() -> Config:
    base = Config()
    p = argparse.ArgumentParser(description="Train SARB with GMM prototypes and Partial-SupCon")
    # 数据集与路径
    p.add_argument("--data_root", type=str, default=base.data_root)
    p.add_argument("--train_image_dir", type=str, default=base.train_image_dir)
    p.add_argument("--train_annotation", type=str, default=base.train_annotation)
    p.add_argument("--val_image_dir", type=str, default=base.val_image_dir)
    p.add_argument("--val_annotation", type=str, default=base.val_annotation)
    p.add_argument("--output_dir", type=str, default="")
    p.add_argument("--run_name", type=str, default="")

    # 关键实验参数（兼容原仓库的驼峰命名）
    p.add_argument("--prob", type=float, default=base.prob, help="已知标签比例，如 0.5")
    p.add_argument("--prototypeNum", "--prototype_num", dest="prototype_num", type=int,
                   default=base.prototype_num, help="每个类别的 GMM 组件数（原型数）")
    p.add_argument("--recomputePrototypeInterval", "--prototype_recompute_interval",
                   dest="prototype_recompute_interval", type=int, default=base.prototype_recompute_interval)
    p.add_argument("--mixupEpoch", "--mixup_start_epoch", dest="mixup_start_epoch", type=int,
                   default=base.mixup_start_epoch)
    p.add_argument("--supConTemp", "--supcon_temp", dest="supcon_temp", type=float,
                   default=base.supcon_temp, help="Partial-SupCon 温度系数")
    p.add_argument("--supConWeight", "--supcon_weight", dest="supcon_weight", type=float,
                   default=base.supcon_weight, help="Partial-SupCon 损失权重")

    # 模型与训练
    p.add_argument("--backbone", type=str, default=base.backbone, choices=["resnet50", "resnet101"])
    p.add_argument("--imageSize", "--image_size", dest="image_size", type=int, default=base.image_size)
    p.add_argument("--featureDim", "--feature_dim", dest="feature_dim", type=int, default=base.feature_dim)
    p.add_argument("--gmmSubspaceDim", "--gmm_subspace_dim", dest="gmm_subspace_dim", type=int,
                   default=base.gmm_subspace_dim)
    p.add_argument("--gmmReg", "--gmm_reg", dest="gmm_reg", type=float, default=base.gmm_reg)
    p.add_argument("--gmmMinSamples", "--gmm_min_samples", dest="gmm_min_samples", type=int,
                   default=base.gmm_min_samples)
    p.add_argument("--epochs", type=int, default=base.epochs)
    p.add_argument("--batchSize", "--batch_size", dest="batch_size", type=int, default=base.batch_size)
    p.add_argument("--lr", type=float, default=base.lr)
    p.add_argument("--weightDecay", "--weight_decay", dest="weight_decay", type=float, default=base.weight_decay)
    p.add_argument("--lrStep", "--lr_step", dest="lr_step", type=int, default=base.lr_step)
    p.add_argument("--workers", type=int, default=base.workers)
    p.add_argument("--printFreq", "--print_freq", dest="print_freq", type=int, default=base.print_freq)
    p.add_argument("--seed", type=int, default=base.seed)
    p.add_argument("--labelSeed", "--label_seed", dest="label_seed", type=int, default=base.label_seed)
    p.add_argument("--max_train_images", type=int, default=base.max_train_images)
    p.add_argument("--max_val_images", type=int, default=base.max_val_images)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_freeze", action="store_true")
    args = p.parse_args()

    cfg = Config(**vars(base))
    for k, v in vars(args).items():
        if k in cfg.__dataclass_fields__ and v is not None:
            setattr(cfg, k, v)
    cfg.pretrained = not args.no_pretrained
    cfg.amp = not args.no_amp
    cfg.freeze_backbone_except_layer4 = not args.no_freeze
    # 训练集与验证集目录可由 data_root 推导
    if args.data_root != base.data_root:
        cfg.train_image_dir = os.path.join(args.data_root, "train2014")
        cfg.val_image_dir = os.path.join(args.data_root, "val2014")
        cfg.train_annotation = os.path.join(args.data_root, "annotations", "instances_train2014.json")
        cfg.val_annotation = os.path.join(args.data_root, "annotations", "instances_val2014.json")
    return cfg


# ============================================================================
# 原型重估
# ============================================================================
@torch.no_grad()
def recompute_prototypes(model: SARBImproved, loader: DataLoader,
                         device: torch.device, max_batches: int = 0,
                         amp: bool = True) -> Dict[str, float]:
    """遍历训练集，收集每个类别的已知正样本语义特征，并拟合 GMM 原型。"""
    model.eval()
    buckets: List[List[torch.Tensor]] = [[] for _ in range(model.num_classes)]
    use_amp = bool(amp and device.type == "cuda")
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        images = batch[1].to(device, non_blocking=True)
        target = batch[2].to(device, non_blocking=True)       # 部分标签：只使用已知正样本
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            semantic = model.encode_semantic(images)
        # 每个类别单独取出 batch 内正样本，搬到 CPU 节省显存
        for c in range(model.num_classes):
            m = target[:, c] > 0
            if bool(m.any()):
                buckets[c].append(semantic[m, c].detach().float().cpu())

    stats = model.set_prototypes_from_buckets(buckets)
    model.train()
    return stats


# ============================================================================
# 训练与保存
# ============================================================================
def save_checkpoint(path: str, model: SARBImproved, cfg: Config, epoch: int,
                    metrics: Dict[str, float]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({
        "epoch": epoch,
        "model_cfg": cfg.to_dict(),
        "state_dict": state,
        "metrics": metrics,
    }, path)


def train_one_epoch(model: SARBImproved, loader: DataLoader, optimizer, scaler,
                    criterion_bce: nn.Module, criterion_sup: nn.Module,
                    device: torch.device, epoch: int, cfg: Config) -> Dict[str, float]:
    model.train()
    if cfg.freeze_backbone_except_layer4:
        model.backbone.eval()
        model.backbone.body[7].train()

    meters = {k: AverageMeter() for k in
              ["total", "bce", "supcon", "ilrb", "plrb"]}
    use_amp = bool(cfg.amp and device.type == "cuda")
    t0 = time.time()

    for bi, batch in enumerate(loader):
        images = batch[1].to(device, non_blocking=True)
        target = batch[2].to(device, non_blocking=True)       # 1 / -1 / 0
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(images, target=target, return_aux=True)
            loss_bce = criterion_bce(out["logits"], target)
            loss_sup = criterion_sup(out["proj"], target)
            loss = loss_bce + cfg.supcon_weight * loss_sup

            loss_ilrb = torch.zeros((), device=device)
            loss_plrb = torch.zeros((), device=device)
            if "mixed_logits_1" in out:
                loss_ilrb = criterion_bce(out["mixed_logits_1"], out["mixed_target_1"])
                loss_plrb = criterion_bce(out["mixed_logits_2"], out["mixed_target_2"])
                loss = loss + loss_ilrb + loss_plrb

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 约束可学习混合系数，避免越界
        with torch.no_grad():
            model.alpha.data.clamp_(0.0, 1.0)
            model.beta.data.clamp_(0.0, 1.0)

        bs = images.size(0)
        meters["total"].update(loss.item(), bs)
        meters["bce"].update(loss_bce.item(), bs)
        meters["supcon"].update(loss_sup.item(), bs)
        meters["ilrb"].update(loss_ilrb.item(), bs)
        meters["plrb"].update(loss_plrb.item(), bs)

        if (bi + 1) % max(1, cfg.print_freq) == 0:
            print(f"[Train] epoch {epoch} [{bi + 1}/{len(loader)}] "
                  f"loss={meters['total'].avg:.4f} bce={meters['bce'].avg:.4f} "
                  f"supcon={meters['supcon'].avg:.4f} ilrb={meters['ilrb'].avg:.4f} "
                  f"plrb={meters['plrb'].avg:.4f} alpha={model.alpha.item():.3f} "
                  f"beta={model.beta.item():.3f} ({time.time() - t0:.1f}s)")

    stats = {k: m.avg for k, m in meters.items()}
    stats["seconds"] = time.time() - t0
    return stats


def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | backbone={cfg.backbone} | image_size={cfg.image_size} | "
          f"prob={cfg.prob} | prototypeNum={cfg.prototype_num}")

    # 输出目录：未指定时按关键参数命名
    if not cfg.output_dir:
        cfg.output_dir = os.path.join(str(Config().output_dir), f"sarb_prob{cfg.prob}_proto{cfg.prototype_num}")
    run_dir = os.path.join(cfg.output_dir, cfg.run_name) if cfg.run_name else cfg.output_dir
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train_metrics.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)

    # 数据集
    train_set = COCOPartialDataset(
        cfg.train_image_dir, cfg.train_annotation, train=True, prob=cfg.prob,
        image_size=cfg.image_size, seed=cfg.seed, label_seed=cfg.label_seed,
        num_classes=cfg.num_classes, max_images=cfg.max_train_images,
    )
    val_set = COCOPartialDataset(
        cfg.val_image_dir, cfg.val_annotation, train=False, prob=1.0,
        image_size=cfg.image_size, num_classes=cfg.num_classes,
        max_images=cfg.max_val_images,
    )
    print(f"Train: {len(train_set)} images | Val: {len(val_set)} images | "
          f"Train known-label ratio≈{cfg.prob:.0%}")

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.workers, pin_memory=(device.type == "cuda"),
                              drop_last=(len(train_set) > cfg.batch_size))
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.workers, pin_memory=(device.type == "cuda"))

    # 类别共现图：只统计训练集中“已知为正”的标签，避免使用未知标签造成信息泄漏
    adjacency = torch.from_numpy(compute_cooccurrence(train_set.partial_labels))
    model = build_model(cfg, adjacency=adjacency, num_classes=cfg.num_classes).to(device)
    if cfg.freeze_backbone_except_layer4:
        model.freeze_backbone_except_layer4()

    # 断点恢复
    start_epoch = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resume from {cfg.resume}, start_epoch={start_epoch}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_all / 1e6:.1f}M total, {n_train / 1e6:.1f}M trainable")
    optimizer = torch.optim.Adam(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma)
    criterion_bce = PartialBCELoss()
    criterion_sup = PartialSupConLoss(temperature=cfg.supcon_temp, eps=cfg.supcon_eps)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_map = -1.0
    for epoch in range(start_epoch, cfg.epochs):
        # 原型计算：从 mixup_start_epoch 开始，此后每 interval 个 epoch 重算一次
        if epoch >= cfg.mixup_start_epoch and (epoch == cfg.mixup_start_epoch or
                                              (epoch - cfg.mixup_start_epoch) % cfg.prototype_recompute_interval == 0):
            print(f"[Prototype] epoch {epoch}: re-estimating GMM prototypes on training features...")
            stats = recompute_prototypes(model, train_loader, device, amp=use_amp)
            print(f"[Prototype] ready: classes={stats.get('classes', 0)} "
                  f"components={stats.get('components', 0)} fallback={stats.get('fallback', 0)}")

        train_stats = train_one_epoch(model, train_loader, optimizer, scaler,
                                      criterion_bce, criterion_sup, device, epoch, cfg)
        scheduler.step()

        # 验证集始终使用完整标签；报告中指标均为百分比
        metrics = evaluate(model, val_loader, device, amp=use_amp, verbose=True)
        record = {
            "epoch": epoch,
            "train": train_stats,
            "val": {k: v for k, v in metrics.items() if k != "per_class_AP"},
            "lr": optimizer.param_groups[0]["lr"],
            "alpha": float(model.alpha.item()),
            "beta": float(model.beta.item()),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        mAP = metrics["mAP"]
        if mAP > best_map:
            best_map = mAP
            save_checkpoint(os.path.join(run_dir, "best.pth"), model, cfg, epoch, metrics)
            print(f"[Best] epoch {epoch}: mAP={mAP:.2f} saved to {os.path.join(run_dir, 'best.pth')}")
        save_checkpoint(os.path.join(run_dir, "last.pth"), model, cfg, epoch, metrics)

    print(f"Training finished. Best mAP={best_map:.2f}")


if __name__ == "__main__":
    main()
