# -*- coding: utf-8 -*-
# 【文件名：model.py】
"""model.py —— 改进的 SARB 部分标签多标签识别模型。

结构概览：
    ResNet 特征图
      → 通道压缩 2048→1024
      → 语义解耦（类别注意力）得到类别级语义特征 s ∈ R^{B×80×1024}
      → 门控图网络 GatedGNN（类别共现图）
      → 逐类别分类器输出 logits

训练阶段额外启用：
    ILRB：实例级表示混合（带可学习系数 α）
    PLRB：原型级表示混合（GMM 多原型 + 可学习系数 β）
    Partial-SupCon：投影头把类别语义映射到低维单位球，供 loss.py 使用

GMM 模块（AdaptiveGaussianMixture）：
    针对 1024 维语义特征直接拟合满协方差 GMM 时常见的协方差奇异 / 显存过高问题：
      1) 先在类内做 PCA 降到 gmm_subspace_dim（默认 64）维；
      2) 在子空间拟合满协方差 GMM，协方差每一步加自适应岭正则；
      3) Cholesky 分解失败时自动提高 jitter，仍失败则退化为对角协方差；
      4) 组件数按有效样本量自适应：K_c = min(prototype_num, max(1, n // min_per_component))；
      5) 用 responsibilities 在原始 1024 维空间加权回投，得到 K_c 个类别原型。
"""
from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from config import Config


# ============================================================================
# 1. 骨干网络与语义解耦
# ============================================================================
class ResNetBackbone(nn.Module):
    """只输出 layer4 后的空间特征图，不接全局池化与 fc。"""

    def __init__(self, name: str = "resnet101", pretrained: bool = True):
        super().__init__()
        name = name.lower()
        if name not in ("resnet50", "resnet101", "resnet18", "resnet34"):
            raise ValueError(f"不支持的骨干网络: {name}")
        weights = None
        if pretrained:
            try:
                # 固定使用 ImageNet-1K V1 权重，避免不同 torchvision 版本 DEFAULT 漂移
                weight_map = {
                    "resnet18": tv_models.ResNet18_Weights.IMAGENET1K_V1,
                    "resnet34": tv_models.ResNet34_Weights.IMAGENET1K_V1,
                    "resnet50": tv_models.ResNet50_Weights.IMAGENET1K_V1,
                    "resnet101": tv_models.ResNet101_Weights.IMAGENET1K_V1,
                }
                weights = weight_map[name]
            except Exception as exc:  # 离线环境允许退回随机初始化
                warnings.warn(f"无法加载 {name} 预训练权重（{exc}），将使用随机初始化。")
        net = getattr(tv_models, name)(weights=weights)
        # conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.out_channels = 2048 if name in ("resnet50", "resnet101") else 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class SemanticDecoupling(nn.Module):
    """按类别注意力把空间特征图解耦为类别级语义向量。

    与直接使用全局池化不同，本模块为每个类别学习一个空间注意力图，
    使 "person" 关注人物区域、"car" 关注车辆区域，得到类别特定的语义表示。
    为控制显存，注意力先在 attn_dim=128 维空间计算，再加权 sum 1024 维特征。
    """

    def __init__(self, num_classes: int, image_dim: int, word_dim: int,
                 attn_dim: int = 128, intermedia_dim: int = 1024):
        super().__init__()
        self.num_classes = num_classes
        # 可学习的类别语义嵌入：不依赖外部 GloVe / word vector 文件，仓库自包含
        self.class_embedding = nn.Parameter(torch.randn(num_classes, word_dim) * 0.02)
        self.img_proj = nn.Linear(image_dim, intermedia_dim)
        self.img_attn = nn.Linear(image_dim, attn_dim, bias=False)
        self.cls_attn = nn.Linear(word_dim, attn_dim, bias=False)
        self.attn_score = nn.Linear(attn_dim, 1)
        self.out_dim = intermedia_dim

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """feature_map: (B, C, H, W) → semantic: (B, K, D)。"""
        bsz, _, h, w = feature_map.shape
        n = h * w
        flat = feature_map.flatten(2).transpose(1, 2)          # (B, N, C)
        value = self.img_proj(flat)                            # (B, N, D)
        img_a = self.img_attn(flat)                            # (B, N, A)
        cls_a = self.cls_attn(self.class_embedding)            # (K, A)
        # (B, N, 1, A) * (1, 1, K, A) → (B, N, K, A) → score (B, N, K)
        pair = torch.tanh(img_a.unsqueeze(2) * cls_a.view(1, 1, self.num_classes, -1))
        score = self.attn_score(pair).squeeze(-1)              # (B, N, K)
        attn = torch.softmax(score, dim=1)                     # 每个类别在 N 个位置上的权重
        semantic = torch.einsum("bnk,bnd->bkd", attn, value)   # (B, K, D)
        return semantic


# ============================================================================
# 2. 门控图网络与逐类别分类器
# ============================================================================
class GatedGNN(nn.Module):
    """类别共现图上的门控消息传递（与 SARB / SSGRL 的 GNN 结构一致）。"""

    def __init__(self, dim: int, steps: int, adjacency: torch.Tensor):
        super().__init__()
        self.dim = dim
        self.steps = steps
        # adjacency[i, j] = P(j | i)，in/out 两个方向分别传播
        self.register_buffer("in_matrix", adjacency.float().contiguous())
        self.register_buffer("out_matrix", adjacency.t().contiguous())
        self.fc1_w, self.fc1_u = nn.Linear(2 * dim, dim), nn.Linear(dim, dim)
        self.fc2_w, self.fc2_u = nn.Linear(2 * dim, dim), nn.Linear(dim, dim)
        self.fc3_w, self.fc3_u = nn.Linear(2 * dim, dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, K, D) → (B, K, D)。"""
        bsz, num_nodes, _ = x.shape
        nodes = x
        in_m = self.in_matrix.unsqueeze(0).expand(bsz, -1, -1)
        out_m = self.out_matrix.unsqueeze(0).expand(bsz, -1, -1)
        for _ in range(self.steps):
            msg = torch.cat((torch.bmm(in_m, nodes), torch.bmm(out_m, nodes)), dim=2)
            msg = msg.reshape(bsz * num_nodes, -1)
            flat = nodes.reshape(bsz * num_nodes, -1)
            z = torch.sigmoid(self.fc1_w(msg) + self.fc1_u(flat))
            r = torch.sigmoid(self.fc2_w(msg) + self.fc2_u(flat))
            h = torch.tanh(self.fc3_w(msg) + self.fc3_u(r * flat))
            nodes = ((1.0 - z) * flat + z * h).view(bsz, num_nodes, -1)
        return nodes


class ClassWiseClassifier(nn.Module):
    """把图特征与语义特征拼接后，为每个类别输出一个 logit。"""

    def __init__(self, num_classes: int, in_dim: int, out_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(2 * in_dim, out_dim)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(num_classes, out_dim))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_feature: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        bsz, num_classes, _ = semantic.shape
        fused = torch.tanh(self.fc(torch.cat([graph_feature, semantic], dim=-1)))
        fused = self.drop(fused)
        return (fused * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)


# ============================================================================
# 3. 自适应高斯混合模型（GMM 原型模块的核心）
# ============================================================================
class AdaptiveGaussianMixture:
    """带子空间降维、协方差正则与自动降级的 GMM。

    设计目标并不是用 GMM 做生成采样，而是稳定估计每个类别的多个原型：
      - 输入 x: (n, d) 的类内正样本语义特征；
      - 在 q 维 PCA 子空间内以满协方差 GMM 做 EM；
      - 用最终 responsibilities 回原空间求加权均值，得到 (k, d) 原型。
    """

    def __init__(self, n_components: int = 10, subspace_dim: int = 64,
                 max_iter: int = 30, reg_covar: float = 1e-4,
                 shrinkage: float = 0.05, tol: float = 1e-5,
                 min_per_component: int = 8, seed: int = 0):
        self.requested_components = int(n_components)
        self.subspace_dim = int(subspace_dim)
        self.max_iter = int(max_iter)
        self.reg_covar = float(reg_covar)
        self.shrinkage = float(shrinkage)
        self.tol = float(tol)
        self.min_per_component = max(1, int(min_per_component))
        self.seed = int(seed)

    @torch.no_grad()
    def fit(self, features: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """features: (n, d) → (k, d) 原型 + 拟合诊断信息。"""
        x = features.float()
        if x.dim() != 2:
            raise ValueError("features 需要是 (n, d)")
        n, d = x.shape
        if n == 0:
            raise ValueError("空类无法拟合 GMM")

        # 组件数自适应：每组件至少 min_per_component 个有效样本；样本过少则只保留 1 个
        k = max(1, min(self.requested_components, n // self.min_per_component))
        k = min(k, n)
        gen = torch.Generator(device=x.device).manual_seed(self.seed)

        # ---------------- 3.1 PCA 子空间降维 ----------------
        x_mean = x.mean(dim=0, keepdim=True)
        xc = x - x_mean
        q = min(self.subspace_dim, d, max(1, n - 1))
        if d > q and n > q + 1:
            # 用低秩 SVD 求前 q 个主方向；torch.pca_lowrank 内存为 O(n q)
            _, _, v = torch.pca_lowrank(xc, q=q, center=False, niter=2)
            z = xc @ v                                        # (n, q)
        else:
            v = None
            z = xc
        q = z.shape[1]

        # ---------------- 3.2 k-means++ 初始化 ----------------
        centers = self._kmeanspp_init(z, k, gen)
        hard = self._assign(z, centers)
        for _ in range(10):
            new_centers = []
            for j in range(k):
                mask = hard == j
                if bool(mask.any()):
                    new_centers.append(z[mask].mean(dim=0))
                else:
                    new_centers.append(z[torch.randint(0, n, (1,), generator=gen, device=z.device)].squeeze(0))
            centers = torch.stack(new_centers, dim=0)
            new_hard = self._assign(z, centers)
            if torch.equal(new_hard, hard):
                break
            hard = new_hard

        # 责任度初始化（硬分配 + 平滑，避免空组件）
        resp = F.one_hot(hard, num_classes=k).float()
        resp = 0.9 * resp + 0.1 / k
        resp = resp / resp.sum(dim=1, keepdim=True)

        reg = self.reg_covar
        mean = centers.clone()
        weights = resp.mean(dim=0).clamp_min(1e-6)
        weights = weights / weights.sum()
        prev_ll = -float("inf")
        used_fallback = 0
        mean_cond = 1.0

        # ---------------- 3.3 EM 迭代 ----------------
        for it in range(self.max_iter):
            log_prob = self._estimate_log_prob(z, mean, weights, resp, reg)
            log_norm = torch.logsumexp(log_prob, dim=1)
            ll = float(log_norm.mean().item())
            resp = torch.softmax(log_prob, dim=1)
            nk = resp.sum(dim=0).clamp_min(1e-6)
            weights = (nk / nk.sum()).clamp_min(1e-6)
            weights = weights / weights.sum()
            mean = (resp.t() @ z) / nk.unsqueeze(1)

            # M 步：更新协方差在 _estimate_log_prob 中按需完成；这里更新一次以供下轮使用
            resp, mean, weights, reg, fb, mean_cond = self._m_step(z, resp, mean, weights, reg)
            used_fallback = max(used_fallback, fb)

            if it > 0 and abs(ll - prev_ll) < self.tol * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll

        # 最终责任度（一次 E 步）
        log_prob = self._estimate_log_prob(z, mean, weights, resp, reg)
        resp = torch.softmax(log_prob, dim=1)

        # ---------------- 3.4 回投原空间 ----------------
        # 原型 = 该组件责任度加权的原始特征均值；比直接 V @ μ 更精确，且与特征同尺度
        nk = resp.sum(dim=0).clamp_min(1e-6)
        proto = (resp.t() @ x) / nk.unsqueeze(1)             # (k, d)
        # 若因数值问题出现 NaN/Inf，回退到类内总体均值
        if not torch.isfinite(proto).all():
            proto = x.mean(dim=0, keepdim=True).repeat(k, 1)
            used_fallback = 1

        info = {
            "n_samples": float(n),
            "n_components": float(k),
            "reg_final": float(reg),
            "fallback": float(used_fallback),
            "mean_cond": float(mean_cond),
        }
        return proto, info

    @staticmethod
    def _kmeanspp_init(z: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
        n = z.shape[0]
        centers = [z[torch.randint(0, n, (1,), generator=gen, device=z.device)].squeeze(0)]
        dist2 = ((z - centers[0]) ** 2).sum(dim=1)
        for _ in range(1, k):
            total = dist2.sum()
            if float(total.item()) <= 1e-12:
                idx = torch.randint(0, n, (1,), generator=gen, device=z.device)
            else:
                probs = dist2 / total
                idx = torch.multinomial(probs, 1, generator=gen)
            c = z[idx].squeeze(0)
            centers.append(c)
            dist2 = torch.minimum(dist2, ((z - c) ** 2).sum(dim=1))
        return torch.stack(centers, dim=0)

    @staticmethod
    def _assign(z: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(z, centers)          # (n, k)
        return dist.argmin(dim=1)

    def _m_step(self, z: torch.Tensor, resp: torch.Tensor, mean: torch.Tensor,
                weights: torch.Tensor, reg: float):
        """更新协方差并返回本轮实际使用的正则与诊断信息。"""
        # 这里只计算/缓存协方差诊断（条件数），协方差在 E 步中由 resp 重建；
        # 该实现保持每次 E 步协方差一致，避免额外存储 k 个 q×q 矩阵。
        nk = resp.sum(dim=0).clamp_min(1e-6)
        conds = []
        fb = 0
        for j in range(mean.shape[0]):
            diff = z - mean[j]
            cov = (diff * resp[:, j:j + 1]).t() @ diff / nk[j]
            cov = cov + reg * torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
            # 条件数仅作日志，不参与反向传播
            try:
                conds.append(float(torch.linalg.cond(cov).item()))
            except Exception:
                conds.append(1e12)
        mean_cond = float(sum(conds) / max(1, len(conds)))
        return resp, mean, weights, reg, fb, mean_cond

    def _estimate_log_prob(self, z: torch.Tensor, mean: torch.Tensor,
                           weights: torch.Tensor, resp: torch.Tensor,
                           reg: float) -> torch.Tensor:
        """计算每个样本属于各高斯分量的对数概率。

        协方差用当前责任度在子空间内估计：
            Σ_j = Σ_b r_bj (z_b-μ_j)(z_b-μ_j)^T / N_j
        并做三步稳定化：
            (a) 加 reg·I；
            (b) 向各向同性协方差收缩（shrinkage）；
            (c) Cholesky 失败时 reg ×10 重试，仍失败则退化为对角协方差。
        """
        n, q = z.shape
        out = []
        eye = torch.eye(q, device=z.device, dtype=z.dtype)
        log2pi = math.log(2.0 * math.pi)

        for j in range(mean.shape[0]):
            nk = resp[:, j].sum().clamp_min(1e-6)
            diff = z - mean[j]
            cov = (diff * resp[:, j:j + 1]).t() @ diff / nk

            # 数值保护 1：特征值下界 + 岭正则 + 收缩
            trace = torch.diagonal(cov).sum()
            cov = (1.0 - self.shrinkage) * cov + self.shrinkage * (trace / q) * eye
            cov = cov + reg * eye

            chol = None
            local_reg = reg
            for _ in range(4):
                chol, info = torch.linalg.cholesky_ex(cov)
                if int(info.item()) == 0:
                    break
                local_reg *= 10.0
                cov = cov + (local_reg - reg) * eye
                chol = None
            if chol is None:
                # 数值保护 2：满协方差 Cholesky 仍失败 → 退化为对角协方差
                var = torch.diagonal(cov).clamp_min(1e-6)
                log_det = torch.log(var).sum()
                quad = (diff.pow(2) / var.unsqueeze(0)).sum(dim=1)
            else:
                log_det = 2.0 * torch.log(torch.diagonal(chol)).sum()
                solved = torch.linalg.solve_triangular(chol, diff.t(), upper=False)  # (q, n)
                quad = solved.pow(2).sum(dim=0)

            log_prob = -0.5 * (q * log2pi + log_det + quad)
            log_prob = log_prob + torch.log(weights[j].clamp_min(1e-8))
            out.append(log_prob)

        return torch.stack(out, dim=1)          # (n, k)


# ============================================================================
# 4. 改进 SARB 主模型
# ============================================================================
class SARBImproved(nn.Module):
    """融合 GMM 原型与 Partial-SupCon 的 SARB 模型。"""

    def __init__(self, cfg: Config, adjacency: Optional[torch.Tensor] = None,
                 num_classes: int = 80):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.feature_dim = cfg.feature_dim
        if adjacency is None:
            adjacency = torch.eye(num_classes)
        adjacency = adjacency.float()
        # 保证每行有自环，避免孤立节点
        adjacency = adjacency + torch.eye(num_classes)
        adjacency = adjacency / adjacency.sum(dim=1, keepdim=True).clamp_min(1e-8)

        self.backbone = ResNetBackbone(cfg.backbone, cfg.pretrained)
        self.change_channel = nn.Sequential(
            nn.Conv2d(self.backbone.out_channels, cfg.feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(cfg.feature_dim),
            nn.ReLU(inplace=True),
        )
        self.decoupling = SemanticDecoupling(num_classes, cfg.feature_dim,
                                             cfg.word_dim, cfg.attn_dim, cfg.feature_dim)
        self.gnn = GatedGNN(cfg.feature_dim, cfg.graph_steps, adjacency)
        self.classifier = ClassWiseClassifier(num_classes, cfg.feature_dim,
                                              cfg.feature_dim, cfg.dropout)
        self.proj_head = nn.Sequential(
            nn.Linear(cfg.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, cfg.proj_dim),
        )

        # 可学习混合系数，训练时限制在 [0, 1]
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

        # GMM 原型库：(K, M, D)。inference 不使用，但随 state_dict 保存，便于中断恢复。
        self.register_buffer("prototype_bank", torch.zeros(num_classes, cfg.prototype_num, cfg.feature_dim))
        self.register_buffer("prototype_valid", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("prototypes_ready", torch.tensor(False))

    # ------------------------------------------------------------------ 前向
    def encode_semantic(self, images: torch.Tensor) -> torch.Tensor:
        fmap = self.backbone(images)
        return self.encode_semantic_from_map(fmap)

    def encode_semantic_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        """fmap: (B, 2048, H, W) → semantic (B, K, 1024)。"""
        fmap = self.change_channel(fmap)
        # 统一池化到 7×7，兼顾空间分辨率与显存；448 输入时为 14×14→7×7
        if fmap.shape[-2:] != (7, 7):
            fmap = F.adaptive_avg_pool2d(fmap, (7, 7))
        return self.decoupling(fmap)

    def classify_semantic(self, semantic: torch.Tensor) -> torch.Tensor:
        graph_feature = self.gnn(semantic)
        return self.classifier(graph_feature, semantic)

    def project(self, semantic: torch.Tensor) -> torch.Tensor:
        return self.proj_head(semantic)

    def forward(self, images: torch.Tensor, target: Optional[torch.Tensor] = None,
                return_aux: bool = False) -> Dict[str, torch.Tensor]:
        semantic = self.encode_semantic(images)
        return self._forward_from_semantic(semantic, target, return_aux)

    def forward_from_feature_map(self, fmap: torch.Tensor, target: Optional[torch.Tensor] = None,
                                 return_aux: bool = False) -> Dict[str, torch.Tensor]:
        """供预提取特征图的轻量演示训练使用；与 forward 共享全部头部逻辑。"""
        semantic = self.encode_semantic_from_map(fmap)
        return self._forward_from_semantic(semantic, target, return_aux)

    def _forward_from_semantic(self, semantic: torch.Tensor, target: Optional[torch.Tensor],
                               return_aux: bool) -> Dict[str, torch.Tensor]:
        logits = self.classify_semantic(semantic)
        proj = self.project(semantic)
        out: Dict[str, torch.Tensor] = {"logits": logits, "semantic": semantic, "proj": proj}

        # 推理或未提供标签：只返回主分支结果
        if (not self.training) or target is None or (not return_aux):
            return out

        # 无可用原型时跳过混合分支（训练早期或原型尚未计算）
        if not bool(self.prototypes_ready):
            return out

        # ---------------- ILRB：实例级表示混合 ----------------
        alpha = self.alpha.clamp(0.0, 1.0)
        semantic_flip = torch.flip(semantic, dims=[0])
        target_flip = torch.flip(target, dims=[0])
        coef = torch.ones_like(target)
        # 只在 "当前样本未知、配对样本已知" 的位置做混合
        coef[(target == 0) & (target_flip != 0)] = alpha
        mixed_target_1 = coef * target + (1.0 - coef) * target_flip
        mixed_semantic_1 = coef.unsqueeze(-1) * semantic + (1.0 - coef.unsqueeze(-1)) * semantic_flip
        mixed_logits_1 = self.classify_semantic(mixed_semantic_1)

        # ---------------- PLRB：原型级表示混合 ----------------
        beta = self.beta.clamp(0.0, 1.0)
        bsz = semantic.shape[0]
        device = semantic.device
        unknown = (target == 0) & self.prototype_valid.unsqueeze(0)
        has_unknown = unknown.any(dim=1)
        # 每个样本随机选一个未知类别（只在有效原型类别中选）
        rand_score = torch.rand_like(target) * unknown.float()
        selected_class = rand_score.argmax(dim=1)                # (B,)
        # 为该类别随机抽一个 GMM 原型
        m = self.prototype_bank.shape[1]
        comp = torch.randint(0, m, (bsz,), device=device)
        # prototype_bank 形状为 (类别, 组件, 特征)；按每个样本选中的类别取出对应原型
        proto = self.prototype_bank[selected_class, comp]      # (B, D)

        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[torch.arange(bsz, device=device), selected_class] = has_unknown
        mixed_semantic_2 = beta * semantic + (1.0 - beta) * proto.unsqueeze(1)
        mixed_semantic_2 = torch.where(mask.unsqueeze(-1), mixed_semantic_2, semantic)
        mixed_target_2 = target.clone()
        # 原型来自已知正样本；在选中位置混入 (1-β) 的该类语义，目标设为 1-β
        mixed_target_2[mask] = (1.0 - beta).to(mixed_target_2.dtype)
        mixed_logits_2 = self.classify_semantic(mixed_semantic_2)

        out.update({
            "mixed_logits_1": mixed_logits_1,
            "mixed_target_1": mixed_target_1,
            "mixed_logits_2": mixed_logits_2,
            "mixed_target_2": mixed_target_2,
        })
        return out

    # ------------------------------------------------------------ 原型计算
    @torch.no_grad()
    def set_prototypes_from_buckets(self, buckets: List[List[torch.Tensor]]) -> Dict[str, float]:
        """buckets[c] 是类别 c 的若干正样本语义特征张量列表（CPU/GPU 均可）。"""
        stats = {"classes": 0, "fallback": 0, "components": 0}
        m = self.cfg.prototype_num
        global_feats = []
        for c in range(self.num_classes):
            if len(buckets[c]) > 0:
                global_feats.append(torch.cat([t.reshape(-1, self.feature_dim).float().cpu() for t in buckets[c]], dim=0))
        global_mean = torch.cat(global_feats, dim=0).mean(dim=0) if global_feats else torch.zeros(self.feature_dim)

        for c in range(self.num_classes):
            if len(buckets[c]) == 0:
                proto = global_mean.unsqueeze(0).repeat(m, 1)
                self.prototype_bank[c].copy_(proto.to(self.prototype_bank.device))
                self.prototype_valid[c] = False
                stats["fallback"] += 1
                continue

            feats = torch.cat([t.reshape(-1, self.feature_dim).float().cpu() for t in buckets[c]], dim=0)
            n = feats.shape[0]
            if n < self.cfg.gmm_min_samples:
                # 样本太少：用类内均值作为单原型，并标记为无效（PLRB 不对该类别采样）
                proto = feats.mean(dim=0, keepdim=True).repeat(m, 1)
                self.prototype_bank[c].copy_(proto.to(self.prototype_bank.device))
                self.prototype_valid[c] = False
                stats["fallback"] += 1
                continue

            gmm = AdaptiveGaussianMixture(
                n_components=m, subspace_dim=self.cfg.gmm_subspace_dim,
                max_iter=self.cfg.gmm_max_iter, reg_covar=self.cfg.gmm_reg,
                shrinkage=self.cfg.gmm_shrinkage,
                min_per_component=self.cfg.gmm_min_per_component,
                seed=self.cfg.seed + c,
            )
            try:
                proto, info = gmm.fit(feats)
                if proto.shape[0] < m:
                    # 组件数自适应减少：复制已有原型补足 M 槽位
                    repeat = (m + proto.shape[0] - 1) // proto.shape[0]
                    proto = proto.repeat(repeat, 1)[:m]
                elif proto.shape[0] > m:
                    proto = proto[:m]
                self.prototype_bank[c].copy_(proto.to(self.prototype_bank.device))
                self.prototype_valid[c] = True
                stats["classes"] += 1
                stats["components"] += int(info.get("n_components", m))
                stats["fallback"] += int(info.get("fallback", 0))
            except Exception as exc:
                warnings.warn(f"类别 {c} 的 GMM 拟合失败（{exc}），回退为类内均值原型。")
                proto = feats.mean(dim=0, keepdim=True).repeat(m, 1)
                self.prototype_bank[c].copy_(proto.to(self.prototype_bank.device))
                self.prototype_valid[c] = False
                stats["fallback"] += 1

        self.prototypes_ready.fill_(True)
        return stats

    def freeze_backbone_except_layer4(self) -> None:
        """按 SARB 原文：冻结前 91 层，仅训练 layer4 与新增模块。"""
        for p in self.backbone.parameters():
            p.requires_grad = False
        # ResNet body 顺序：0 conv1,1 bn1,2 relu,3 maxpool,4 layer1,5 layer2,6 layer3,7 layer4
        for p in self.backbone.body[7].parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # 与原论文一致：backbone 的 BN 统计量保持 eval，只训练 layer4 权重
        if mode and self.cfg.freeze_backbone_except_layer4:
            self.backbone.eval()
            self.backbone.body[7].train()
        return self

    def parameter_groups(self):
        backbone_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (backbone_params if name.startswith("backbone.") else head_params).append(p)
        return backbone_params, head_params


def build_model(cfg: Config, adjacency: Optional[torch.Tensor] = None,
                num_classes: int = 80) -> SARBImproved:
    """工厂函数：按配置构建模型。"""
    return SARBImproved(cfg, adjacency=adjacency, num_classes=num_classes)
