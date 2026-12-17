<!-- 【文件名：README.md】 -->

# SARB-GMM-PartialSupCon

课程作业代码：**面向部分标签多标签图像识别的改进 SARB 框架**。在 SARB（Semantic-Aware Representation Blending, AAAI 2022）的基础上，用 **自适应高斯混合模型（GMM）** 替代 K-Means 提取类别原型，并引入适配部分标签的 **Partial-SupCon** 监督对比损失。

> 仅用于《人工智能》选修课期末课程报告提交，不投稿、不发表。

## 1. 方法要点

- **基线 SARB**：ResNet-101 提取空间特征 → 类别语义解耦（类别注意力）→ 门控图网络（类别共现图）→ 逐类别分类；训练时使用 ILRB（实例级表示混合）与 PLRB（原型级表示混合）补全未知标签。
- **GMM 原型（本仓库改进）**：`model.py` 中的 `AdaptiveGaussianMixture` 替换原版 `sklearn.KMeans`。
  1. 在类内正样本的 PCA 子空间（默认 64 维）拟合**满协方差** GMM，避免 1024 维直接求逆的显存与奇异问题；
  2. 协方差做 `Σ ← (1-λ)Σ + λ·(tr(Σ)/d)I + εI` 收缩，其中 `ε` 为岭正则；
  3. Cholesky 分解失败时自动将 `ε` 放大 10 倍重试，仍失败则退化为对角协方差；
  4. 组件数按类内有效样本量自适应：`K_c = min(prototypeNum, max(1, n_c // min_per_component))`；
  5. 用最终 responsibilities 在原始 1024 维空间加权回投，得到多原型。
- **Partial-SupCon（本仓库改进）**：`loss.py` 中的 `PartialSupConLoss`。以类别为单位构造对比：已知正样本互为正值，已知负样本为负值，**未知标签不参与分子与分母**；使用多正例 SupCon 形式，避免把缺失标注误当负类。
- **损失**：`PartialBCE + λ_sup · PartialSupCon + BCE(ILRB) + BCE(PLRB)`；第 `mixupEpoch`（默认 5）个 epoch 起启用混合分支，每 `recomputePrototypeInterval`（默认 5）个 epoch 重估一次 GMM 原型。

## 2. 环境依赖

- Python ≥ 3.9（开发环境 Python 3.13）
- PyTorch ≥ 2.0，torchvision ≥ 0.15（支持 CUDA 时自动使用 GPU / AMP）
- numpy、Pillow
- 无需 `pycocotools`，`dataset.py` 直接解析 COCO JSON

```bash
pip install torch torchvision numpy pillow
```

> 完整训练建议使用显存 ≥ 16 GB 的 GPU（默认 ResNet-101、448×448、batch size 8）。显存不足时可用 `--backbone resnet50 --imageSize 320 --batchSize 4` 做调试。

## 3. 数据集准备（MS-COCO 2014）

下载 MS-COCO 2014 并解压为如下目录结构（与 `config.py` 默认路径一致）：

```text
data/coco/
├── train2014/                         # 82,801 张训练图像
├── val2014/                           # 40,504 张验证图像（测试时使用其完整标签）
└── annotations/
    ├── instances_train2014.json
    └── instances_val2014.json
```

也可以不移动文件，在命令行传入 `--train_image_dir`、`--train_annotation`、`--val_image_dir`、`--val_annotation`，或只传 `--data_root`（目录需符合上面的结构）。

标签编码：`1` 已知正、`-1` 已知负、`0` 未知。训练集按 `--prob` 随机保留标签（固定随机种子 `--labelSeed 0`）；验证集始终使用完整标签，只在评估时使用。

## 4. 训练

```bash
# 论文主设置：MS-COCO 2014，50% 已知标签，GMM 组件数 10
python train.py \
  --prob 0.5 \
  --prototypeNum 10 \
  --data_root ./data/coco \
  --backbone resnet101 \
  --imageSize 448 \
  --batchSize 8 \
  --epochs 20 \
  --output_dir ./checkpoints/prob50

# 小显存/快速连通性测试
python train.py --prob 0.5 --prototypeNum 10 --backbone resnet50 \
  --imageSize 320 --batchSize 4 --epochs 2 \
  --max_train_images 64 --max_val_images 32 --workers 0 \
  --output_dir ./checkpoints/smoke
```

训练日志写入 `<output_dir>/train_metrics.jsonl`，最优与最新权重分别为 `best.pth`、`last.pth`。

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--prob` | 0.5 | 已知标签比例（0.1~1.0） |
| `--prototypeNum` | 10 | 每个类别的 GMM 组件数（原型数上限） |
| `--supConTemp` | 0.07 | Partial-SupCon 温度 |
| `--supConWeight` | 0.1 | Partial-SupCon 损失权重 |
| `--mixupEpoch` | 5 | 从该 epoch 起启用 ILRB / PLRB |
| `--recomputePrototypeInterval` | 5 | GMM 原型重估间隔 |
| `--backbone` | resnet101 | `resnet50` 或 `resnet101` |
| `--imageSize` | 448 | 输入分辨率 |
| `--batchSize` | 8 | 批大小 |
| `--epochs` | 20 | 训练轮数 |
| `--seed` | 2026 | 全局随机种子 |
| `--resume` | 空 | 断点权重路径 |

## 5. 评估

```bash
python eval.py \
  --checkpoint ./checkpoints/prob50/best.pth \
  --image_dir ./data/coco/val2014 \
  --annotation ./data/coco/annotations/instances_val2014.json \
  --batchSize 8 \
  --save_json ./outputs/metrics.json
```

输出指标：`mAP`、`OP`、`OR`、`OF1`、`CP`、`CR`、`CF1`（均为 0~1 小数）。实现细节见 `eval.py` 顶部注释。

## 6. 单张图像推理（仅输出可视化图片）

```bash
# 仓库自带轻量演示权重（约 6.6 MB，mini 子集训练，仅用于跑通并展示推理流程）
python demo_infer.py \
  --image examples/demo_table.jpg \
  --checkpoint checkpoints/demo_lightweight.pth \
  --output outputs/demo_result.png \
  --topk 5

# 用自己完整训练得到的权重
python demo_infer.py \
  --image examples/demo_ski.jpg \
  --checkpoint checkpoints/prob50/best.pth \
  --output outputs/demo_result.png \
  --topk 5
```

`examples/` 下提供 `demo_ski.jpg`、`demo_table.jpg`、`demo_baseball.jpg` 三张 COCO 验证集示例图片。
`demo_infer.py` 只做前向推理并生成一张带置信度条形图的 PNG，不包含任何视频读写逻辑。若机器没有中文字体，图中的中文会自动退回默认字体，但不会影响预测结果。
轻量权重只保存新增模块与分类头参数，骨干在加载时由 `ResNet50_Weights.IMAGENET1K_V1` 恢复；因此首次运行需要联网下载 torchvision 预训练权重（或使用本地缓存）。

## 7. 文件说明

```text
config.py                   超参数、COCO 80 类名称与默认路径
dataset.py                  COCO 部分标签数据集、标签遮挡、类别共现矩阵
model.py                    SARB 改进模型：语义解耦、GatedGNN、AdaptiveGaussianMixture、PLRB/ILRB
loss.py                     PartialBCELoss、PartialSupConLoss
train.py                    训练主脚本（支持 --prob / --prototypeNum 等命令行参数）
eval.py                     评估脚本（mAP、OP、OR、OF1、CP、CR、CF1）
demo_infer.py               单张图片推理与 PNG 可视化
README.md                   本文件
examples/                   三张示例测试图片（demo_ski / demo_table / demo_baseball）
checkpoints/                轻量演示权重 demo_lightweight.pth（mini 子集训练，仅供演示）
```

## 8. 复现说明

- 语义解耦中的类别嵌入采用可学习参数，默认不依赖外部 GloVe / `vectors.npy`，便于仓库自包含；如需要严格对齐原论文，可将 `SemanticDecoupling.class_embedding` 替换为加载词向量矩阵后固定。
- 主实验默认 `--backbone resnet101`，只解冻 `layer4` 与新增模块；若显存有限，可将骨干换为 ResNet-50，或减小 `--imageSize` / `--batchSize`。
- 代码只提供算法实验逻辑：数据集加载、模型、损失、训练、评估与单图推理；仓库不包含任何视频生成或录屏代码。
