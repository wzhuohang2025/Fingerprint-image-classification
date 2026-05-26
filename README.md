# 指纹分类项目

## 测试准确率

**测试集准确率：80.41%**

---

## 项目简介

本项目基于深度学习的指纹图像分类系统，采用 ConvNeXt-Small 作为骨干网络，结合多模态特征融合技术（图像特征 + CSV 特征），实现高精度的指纹分类。

### 核心特性

- **骨干网络**：ConvNeXt-Small 预训练模型
- **多模态融合**：Gated Fusion 机制融合图像特征和 CSV 特征
- **数据增强**：CutMix、随机翻转、旋转、颜色抖动等
- **优化策略**：AdamW 优化器 + Cosine Annealing Warm Restarts 学习率调度

---

## 项目结构

```
finger/
├── classification_dataset/          # 图像数据集
│   ├── train/                      # 训练集
│   ├── val/                        # 验证集
│   └── test/                       # 测试集
├── keypoint_features.csv           # 关键点特征文件
├── physical_features.csv           # 物理特征文件
├── train.py                        # 训练脚本
├── test.py                         # 测试脚本
├── feature_extraction.py           # 特征提取脚本
├── best.pth                        # 最佳模型权重
├── requirements.txt                # 依赖包列表
└── README.md                       # 项目说明文档
```

---

## 环境要求

- **Python**: 3.8
- **CUDA**: 11.3
- **操作系统**: Linux

---

## 安装步骤

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd finger
```

### 2. 创建虚拟环境（推荐）

```bash
conda create -n finger python=3.8
conda activate finger
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

**依赖包列表**：
- pandas==1.5.3
- numpy==1.24.3
- torch==1.13.1+cu113
- torchvision==0.14.1+cu113
- Pillow==9.5.0
- opencv-python==4.8.1.78
- scikit-learn==1.3.0
- scipy==1.10.1
- matplotlib==3.7.1
- seaborn==0.12.2
- tqdm==4.65.0

---

## 数据准备

### 1. 准备图像数据

将指纹图像按照以下结构组织：

```
classification_dataset/
├── train/
│   ├── class_0/
│   ├── class_1/
│   └── ...
├── val/
│   ├── class_0/
│   ├── class_1/
│   └── ...
└── test/
    ├── class_0/
    ├── class_1/
    └── ...
```

### 2. 准备 CSV 特征文件

需要准备两个 CSV 文件：

**keypoint_features.csv**：包含关键点特征
- `image_path`: 图像相对路径
- `split`: 数据划分（train/val/test）
- `class_name`: 类别名称
- `num_kp1`, `num_kp2`: 关键点数量
- `is_left_hand`, `is_right_hand`: 左右手标识
- `is_hard_sample`: 是否困难样本
- `kp1_between_kp2`, `kp1_left_of_kp2`, `kp1_right_of_kp2`: 关键点位置关系

**physical_features.csv**：包含物理特征
- `ridge_density`: 脊线密度
- `contrast`: 对比度
- `cx`, `cy`: 指纹重心坐标

### 3. 提取物理特征（可选）

如果需要重新提取物理特征，运行：

```bash
python feature_extraction.py
```

---

## 训练模型

### 训练命令

```bash
python train.py
```

### 训练参数

- **Batch Size**: 24
- **Epochs**: 160
- **学习率**: 8e-5（初始）
- **图像分辨率**: 512×512
- **优化器**: AdamW (weight_decay=0.05)
- **损失函数**: CrossEntropyLoss (label_smoothing=0.1)
- **数据增强**: CutMix、随机翻转、旋转、颜色抖动

### 训练过程

训练过程中会自动：
- 在验证集上评估模型性能
- 保存最佳模型权重到 `best.pth`
- 每 50 个样本打印训练进度

---

## 测试模型

### 测试命令

```bash
python test.py
```

### 测试功能

- 加载 `best.pth` 模型权重
- 使用测试时增强策略：
  1. 原图
  2. 水平翻转
  3. 垂直翻转
  4. 旋转 +10°
  5. 旋转 -10°
- 输出测试集准确率
- 生成详细的分类报告（precision、recall、f1-score）
- 绘制并保存混淆矩阵到 `test.png`

---

## 模型架构

### ConvNeXtNet

```
输入：
  - 图像 (3×512×512)
  - CSV 特征 (12维)

├── ConvNeXt-Small Backbone
│   └── 输出特征维度: 768
│
├── CSV 分支
│   ├── Linear(12 → 256)
│   ├── LayerNorm
│   ├── GELU
│   ├── Linear(256 → 256)
│   └── GELU
│
├── Gated Fusion
│   ├── Gate Network (768+256 → 512 → 512)
│   ├── Image Projection (768 → 512)
│   └── CSV Projection (256 → 512)
│   └── 输出: 512维融合特征
│
└── 分类器
    ├── LayerNorm(512)
    ├── Linear(512 → 1024)
    ├── GELU
    ├── Dropout(0.5)
    └── Linear(1024 → num_classes)
```

---

## 性能指标

- **测试集准确率**: 80.41%
- **模型大小**: ~100MB
- **推理速度**: ~50ms/张

---


