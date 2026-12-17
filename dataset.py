# -*- coding: utf-8 -*-
# 【文件名：dataset.py】
"""dataset.py —— MS-COCO 2014 部分标签多标签数据集。

标签约定（与 SARB 原论文一致）：
    1  : 已知正标签
   -1  : 已知负标签
    0  : 未知标签（训练时不计入基础 BCE / SupCon）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import COCO_CLASSES


def _read_coco_labels(ann_file: str, num_classes: int = 80,
                      image_dir: Optional[str] = None) -> Tuple[List[str], np.ndarray, List[Tuple[int, int]]]:
    """直接解析 COCO json，返回 (文件名列表, N×C 的 0/1 完整标签, 原图宽高)。

    不依赖 pycocotools，Windows 下少一个编译依赖；同时兼容精简后的
    mini 数据集格式（images 中直接带 labels 字段）。
    """
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    categories = sorted(data["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in categories]
    # 若传入的是标准 COCO，则类别顺序应与 config 中一致；不一致直接报错，避免标签错位。
    if len(names) == num_classes and names != COCO_CLASSES:
        raise ValueError("COCO 类别顺序与 config.COCO_CLASSES 不一致，请检查 annotation 文件。")
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}
    images = data["images"]

    # 建立 image_id -> 正类集合
    pos_sets = {im["id"]: set() for im in images}
    for ann in data.get("annotations", []):
        cid = ann.get("category_id")
        if cid in cat_id_to_idx and ann.get("image_id") in pos_sets:
            pos_sets[ann["image_id"]].add(cat_id_to_idx[cid])

    # 兼容 mini 格式：images 项里自带 labels（0-based 下标）
    labels = np.zeros((len(images), num_classes), dtype=np.float32)
    file_names, sizes = [], []
    for i, im in enumerate(images):
        if "labels" in im and "annotations" not in data:
            for c in im["labels"]:
                labels[i, int(c)] = 1.0
        else:
            for c in pos_sets.get(im["id"], ()):
                labels[i, c] = 1.0
        file_names.append(im.get("file_name", f"{im['id']:012d}.jpg"))
        sizes.append((int(im.get("width", 0)), int(im.get("height", 0))))

    return file_names, labels, sizes


def make_partial_labels(full_labels: np.ndarray, prob: float, seed: int = 0) -> np.ndarray:
    """按已知标签比例随机保留正/负标签，其余置 0。

    参数
    ----
    full_labels : (N, C) 的 0/1 矩阵
    prob        : 每个标签被保留的概率；0.5 即 50% 已知标签
    seed        : 随机种子；固定为 0 时与 SARB 原仓库的生成方式一致
    """
    full = np.asarray(full_labels, dtype=np.float32)
    if prob >= 1.0:
        return np.where(full > 0.5, 1.0, -1.0).astype(np.float32)

    rng = np.random.RandomState(seed)
    keep = rng.rand(*full.shape) < float(prob)          # True 表示该位置标签已知
    partial = np.zeros_like(full, dtype=np.float32)
    partial[keep & (full > 0.5)] = 1.0
    partial[keep & (full <= 0.5)] = -1.0

    # 避免极少数样本全部未知：若整行都未知，则随机保留一个标签。
    empty_rows = np.where(keep.sum(axis=1) == 0)[0]
    for idx in empty_rows:
        c = rng.randint(0, full.shape[1])
        partial[idx, c] = 1.0 if full[idx, c] > 0.5 else -1.0
    return partial


class COCOPartialDataset(Dataset):
    """MS-COCO 2014 部分标签数据集。

    __getitem__ 返回 (index, image_tensor, partial_label, full_label)：
      - partial_label : 训练使用的部分标签（1 / -1 / 0）
      - full_label    : 评估使用的完整真值（1 / -1，不出现 0）
    """

    def __init__(self, image_dir: str, ann_file: str, train: bool = False,
                 prob: float = 0.5, image_size: int = 448, seed: int = 0,
                 label_seed: int = 0, num_classes: int = 80,
                 max_images: int = 0):
        self.image_dir = Path(image_dir)
        self.train = train
        self.prob = prob
        self.num_classes = num_classes

        files, full, _ = _read_coco_labels(ann_file, num_classes=num_classes)
        if max_images and max_images > 0:
            files = files[:max_images]
            full = full[:max_images]

        self.file_names = files
        self.full_labels = full.astype(np.float32)
        # 训练集按 prob 随机遮挡；验证/测试集始终使用完整标签
        self.partial_labels = (make_partial_labels(full, prob, seed=label_seed)
                               if train else np.where(full > 0.5, 1.0, -1.0)).astype(np.float32)

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        if train:
            scale = int(round(image_size * 1.15))
            self.transform = transforms.Compose([
                transforms.Resize((scale, scale), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                normalize,
            ])

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, index: int):
        path = self.image_dir / self.file_names[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        partial = torch.from_numpy(self.partial_labels[index]).float()
        full = torch.from_numpy(self.full_labels[index]).float()
        return index, image, partial, full


def compute_cooccurrence(labels: np.ndarray) -> np.ndarray:
    """由训练标签统计类别共现矩阵，行归一化并保留自环。

    返回 (C, C) 的浮点矩阵 A，A[i, j] = P(j 出现 | i 出现)；
    若类别 i 从未出现，则退化为单位阵的一行，避免图消息传递全为 0。
    """
    y = (np.asarray(labels) > 0.5).astype(np.float32)
    co = y.T @ y                                   # (C, C) 共现次数
    row_sum = co.sum(axis=1, keepdims=True)
    valid = row_sum[:, 0] > 0
    adj = np.zeros_like(co)
    adj[valid, :] = co[valid, :] / row_sum[valid, :]
    for i in range(adj.shape[0]):
        if not valid[i]:
            adj[i, i] = 1.0
    return adj.astype(np.float32)
