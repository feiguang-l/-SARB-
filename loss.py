# -*- coding: utf-8 -*-
# 【文件名：loss.py】
"""loss.py —— 部分标签多标签任务的自定义损失。

包含：
  1. PartialBCELoss      : 只对已知标签计算二元交叉熵；
  2. PartialSupConLoss   : 适配部分标签的多标签监督对比损失；
  3. AdaptiveGMMLoss     : 可选的 GMM 拟合诊断项（默认不加入总损失）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialBCELoss(nn.Module):
    """部分标签二元交叉熵：target=0 的未知位置不产生梯度。"""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        known = target != 0
        if not bool(known.any()):
            return logits.sum() * 0.0
        binary_target = (target[known] > 0).float()
        loss = F.binary_cross_entropy_with_logits(logits[known], binary_target, reduction="none")
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()


class PartialSupConLoss(nn.Module):
    """部分标签监督对比损失（Partial-SupCon）。

    输入 proj: (B, C, D) —— 每个样本在每个类别上的投影语义向量；
         target: (B, C)   —— 1 已知正、-1 已知负、0 未知。
    对每个类别 c 单独计算：
      - 锚点只取已知正样本；
      - 正样本对：两个不同样本在 c 上均为已知正；
      - 负样本：在 c 上为已知负；
      - 未知标签既不进入分子也不进入分母，避免把缺失标注当作负类。
    使用多正例 SupCon 形式：L = -log Σ_{p∈P} exp(sim(a,p)/τ) / Σ_{k∈K\\{a}} exp(sim(a,k)/τ)。
    """

    def __init__(self, temperature: float = 0.07, eps: float = 1e-8):
        super().__init__()
        self.temperature = float(temperature)
        self.eps = float(eps)

    def forward(self, proj: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if proj.dim() != 3:
            raise ValueError("proj 需要是 (B, C, D) 的三维张量")
        z = F.normalize(proj, dim=-1, eps=self.eps)
        bsz, num_classes, _ = z.shape
        if bsz < 2:
            return proj.sum() * 0.0

        device = proj.device
        total = proj.sum() * 0.0
        valid_classes = 0

        for c in range(num_classes):
            t = target[:, c]
            pos_idx = torch.where(t > 0)[0]
            neg_idx = torch.where(t < 0)[0]
            if pos_idx.numel() < 2:
                continue

            zc = z[:, c, :]                                  # (B, D)
            sim = torch.matmul(zc, zc.t()) / self.temperature  # (B, B)
            # 数值稳定：减去每行最大值后再做 logsumexp
            known_idx = torch.cat([pos_idx, neg_idx], dim=0)
            # 对每个正样本锚点，只在已知标签集合中取分母
            anchor_sim = sim[pos_idx][:, known_idx]            # (P, P+N)
            # 掩掉自身位置（自身在 known_idx 中的位置）
            self_pos = torch.arange(pos_idx.numel(), device=device)
            # pos_idx 位于 known_idx 的前 P 个位置
            anchor_sim[self_pos, self_pos] = -1e9

            logits_all = anchor_sim
            # 正样本位置：每个锚点的其他正样本
            pos_mask = torch.zeros_like(logits_all, dtype=torch.bool)
            for row in range(pos_idx.numel()):
                pos_mask[row, :pos_idx.numel()] = True
            pos_mask[self_pos, self_pos] = False

            log_denom = torch.logsumexp(logits_all, dim=1)
            # 只为至少还有一个其他正样本的锚点计算损失
            has_pos = pos_mask.any(dim=1)
            if not bool(has_pos.any()):
                continue
            log_pos = torch.logsumexp(logits_all.masked_fill(~pos_mask, -1e9), dim=1)
            loss_c = (log_denom - log_pos)[has_pos].mean()
            total = total + loss_c
            valid_classes += 1

        if valid_classes == 0:
            return total
        return total / valid_classes


class PrototypeAlignmentLoss(nn.Module):
    """可选的轻量原型对齐项（默认权重 0，不参与主实验）。

    对任意语义特征 s_{b,c} 与其类别原型 p_c 做余弦对齐，用于诊断
    GMM 原型是否漂移；主训练使用 PLRB 的混合预测损失，不依赖该项。
    """

    def __init__(self):
        super().__init__()
        self.cos = nn.CosineSimilarity(dim=-1, eps=1e-8)

    def forward(self, semantic: torch.Tensor, prototypes: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        # semantic: (B, C, D), prototypes: (C, M, D)
        pos = target > 0
        if not bool(pos.any()):
            return semantic.sum() * 0.0
        proto_mean = prototypes.mean(dim=1).unsqueeze(0).expand_as(semantic)
        cos = self.cos(semantic, proto_mean)
        return (1.0 - cos[pos]).mean()
