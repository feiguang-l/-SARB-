# -*- coding: utf-8 -*-
# 【文件名：config.py】
"""config.py —— 全局路径、类别表与实验超参数。

本文件只保存配置，不包含任何数据增强或模型逻辑。
命令行参数在 train.py / eval.py / demo_infer.py 中覆盖这里的默认值。
"""
from dataclasses import dataclass, asdict
from pathlib import Path

# ---------------------------------------------------------------------------
# 项目根目录与基础路径（默认使用项目根目录下的 data/coco）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "coco"
TRAIN_IMAGE_DIR = DATA_ROOT / "train2014"
TRAIN_ANNOTATION = DATA_ROOT / "annotations" / "instances_train2014.json"
VAL_IMAGE_DIR = DATA_ROOT / "val2014"
VAL_ANNOTATION = DATA_ROOT / "annotations" / "instances_val2014.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# MS-COCO 2014 的 80 个类别，顺序与 COCO 官方 category_id 升序一致。
# 数据集加载时会按 JSON 中 categories 的 id 排序，确保这里的下标就是模型类别下标。
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# 类别中文名仅用于 demo 可视化；论文与评估仍使用 COCO 英文名。
COCO_CLASSES_ZH = [
    "人", "自行车", "汽车", "摩托车", "飞机", "公交车", "火车", "卡车", "船",
    "交通灯", "消防栓", "停车标志", "停车计时器", "长椅", "鸟", "猫", "狗", "马",
    "羊", "牛", "大象", "熊", "斑马", "长颈鹿", "背包", "雨伞", "手提包", "领带",
    "行李箱", "飞盘", "滑雪板", "单板滑雪", "运动球", "风筝", "棒球棒", "棒球手套",
    "滑板", "冲浪板", "网球拍", "瓶子", "高脚杯", "杯子", "叉子", "刀", "勺子",
    "碗", "香蕉", "苹果", "三明治", "橙子", "西兰花", "胡萝卜", "热狗", "披萨",
    "甜甜圈", "蛋糕", "椅子", "沙发", "盆栽", "床", "餐桌", "马桶", "电视", "笔记本电脑",
    "鼠标", "遥控器", "键盘", "手机", "微波炉", "烤箱", "烤面包机", "水槽",
    "冰箱", "书", "时钟", "花瓶", "剪刀", "泰迪熊", "吹风机", "牙刷",
]


@dataclass
class Config:
    """一次完整实验的全部可调参数。"""

    # ------------------------- 数据集与随机种子 -------------------------
    dataset: str = "COCO2014"
    data_root: str = str(DATA_ROOT)
    train_image_dir: str = str(TRAIN_IMAGE_DIR)
    train_annotation: str = str(TRAIN_ANNOTATION)
    val_image_dir: str = str(VAL_IMAGE_DIR)
    val_annotation: str = str(VAL_ANNOTATION)
    num_classes: int = 80
    prob: float = 0.5              # 已知标签比例，0.5 表示仅保留 50% 的正/负标注
    label_seed: int = 0            # 部分标签随机掩码的种子（与原论文一致固定为 0）
    seed: int = 2026

    # ------------------------------ 模型结构 ------------------------------
    backbone: str = "resnet101"    # resnet50 / resnet101，均可加载 ImageNet 预训练权重
    pretrained: bool = True
    image_size: int = 448          # 训练与测试输入尺寸（原论文 448×448）
    feature_dim: int = 1024        # 语义解耦后的类别特征维度
    attn_dim: int = 128            # 语义注意力中间维度，降低显存占用
    word_dim: int = 300            # 可学习类别语义嵌入维度
    graph_steps: int = 3           # 门控图网络消息传递步数
    proj_dim: int = 128            # Partial-SupCon 投影头输出维度
    dropout: float = 0.1

    # ------------------------------ 原型模块 ------------------------------
    prototype_num: int = 10        # 每个类别的 GMM 组件数上限
    gmm_subspace_dim: int = 64     # GMM 拟合的 PCA 子空间维度（满协方差在该子空间计算）
    gmm_max_iter: int = 30
    gmm_reg: float = 1e-4          # 协方差岭正则初值
    gmm_shrinkage: float = 0.05    # 协方差向各向同性收缩的比例
    gmm_min_samples: int = 16      # 类内正样本少于此值时不可靠，使用全局均值原型
    gmm_min_per_component: int = 8 # 每个 GMM 组件至少需要的样本数，用于自适应降级组件数
    prototype_recompute_interval: int = 5  # 每 5 个 epoch 重估一次原型
    mixup_start_epoch: int = 5     # 从第 5 个 epoch 起启用 ILRB / PLRB

    # ------------------------------ 损失函数 ------------------------------
    supcon_weight: float = 0.1     # Partial-SupCon 损失权重
    supcon_temp: float = 0.07      # 对比学习温度
    supcon_eps: float = 1e-8

    # ------------------------------ 训练参数 ------------------------------
    epochs: int = 20
    batch_size: int = 8
    lr: float = 1e-5
    weight_decay: float = 5e-4
    lr_step: int = 10              # 每 10 个 epoch 学习率 ×0.1
    lr_gamma: float = 0.1
    workers: int = 4
    print_freq: int = 50
    amp: bool = True               # 仅 CUDA 下生效
    freeze_backbone_except_layer4: bool = True
    max_train_images: int = 0      # 0 表示使用全部；>0 仅用于冒烟测试
    max_val_images: int = 0        # 0 表示使用全部
    output_dir: str = str(OUTPUT_DIR)
    run_name: str = ""             # 可选：在 output_dir 下再建一层子目录
    resume: str = ""               # 可选：断点权重路径

    def to_dict(self):
        return asdict(self)


def class_name(index: int) -> str:
    """按类别下标返回 COCO 英文类别名。"""
    return COCO_CLASSES[int(index)]


def class_name_zh(index: int) -> str:
    """按类别下标返回中文类别名，供 demo 可视化使用。"""
    return COCO_CLASSES_ZH[int(index)]
