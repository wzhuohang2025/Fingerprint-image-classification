#-*- coding: utf-8 -*-
import os, torch, pandas as pd, numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from collections import OrderedDict

# ==========================================
# 1. 模型结构定义 
# ==========================================
class GatedFusion(nn.Module):
    def __init__(self, img_dim, csv_dim, out_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(img_dim + csv_dim, 512),
            nn.GELU(),
            nn.Linear(512, out_dim),
            nn.Sigmoid()
        )
        self.img_proj = nn.Linear(img_dim, out_dim)
        self.csv_proj = nn.Linear(csv_dim, out_dim)

    def forward(self, img_f, csv_f):
        combined = torch.cat([img_f, csv_f], dim=1)
        g = self.gate(combined)
        return g * self.img_proj(img_f) + (1 - g) * self.csv_proj(csv_f)

class ConvNeXtV8Net(nn.Module):
    def __init__(self, num_classes, csv_dim):
        super().__init__()
        self.backbone = models.convnext_small(weights=None)
        img_feature_dim = self.backbone.classifier[2].in_features
        self.backbone.classifier = nn.Identity() 
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.csv_branch = nn.Sequential(
            nn.Linear(csv_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU()
        )
        
        self.fusion = GatedFusion(img_feature_dim, 256, 512)
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, img, csv_feats):
        img_f = self.backbone(img) 
        img_f = self.global_pool(img_f)
        img_f = torch.flatten(img_f, 1)
        csv_f = self.csv_branch(csv_feats.float())
        fused = self.fusion(img_f, csv_f)
        return self.classifier(fused)

# ==========================================
# 2. 推理与评估程序
# ==========================================
def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 权重路径
    model_path = "best.pth"

    # --- 1. 数据对齐与准备 ---
    df_b = pd.read_csv("keypoint_features.csv")
    df_p = pd.read_csv("physical_features.csv")
    df_all = pd.concat([df_b, df_p], axis=1)
    df_all['split'] = df_all['split'].astype(str).str.strip()
    
    feature_cols = ["num_kp1", "num_kp2", "is_left_hand", "is_right_hand", "is_hard_sample", 
                    "kp1_between_kp2", "kp1_left_of_kp2", "kp1_right_of_kp2", "ridge_density", "contrast", "cx", "cy"]
    
    # 获取训练集参数用于归一化
    df_train = df_all[df_all['split'] == 'train']
    if len(df_train) == 0:
        print("错误：未能在 CSV 中找到 'train' 数据，无法对齐归一化参数。")
        return
    
    train_mean = df_train[feature_cols].values.mean(axis=0).astype(np.float32)
    train_std = (df_train[feature_cols].values.std(axis=0) + 1e-6).astype(np.float32)
    
    classes = sorted(df_all["class_name"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df_test = df_all[df_all['split'] == 'test'].reset_index(drop=True)

    if len(df_test) == 0:
        print("错误：测试集样本数为 0，请检查 CSV 中的 split 列是否包含 'test'。")
        return

    # --- 2. 加载模型 ---
    model = ConvNeXtV8Net(len(classes), 12).to(device)
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k == "n_averaged": continue # 过滤 SWA 计数器
            name = k.replace("module.", "") # 移除分布式训练前缀
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=True)
        model.eval()
        print(f"成功加载权重: {model_path}")
    else:
        print(f"找不到权重文件: {model_path}")
        return

    # 基础预处理 (512px)
    base_tf = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    y_true, y_pred = [], []
    print(f"启动推理 (Res: 512) | 样本数: {len(df_test)}")

    # --- 3. 循环推理  ---
    with torch.no_grad():
        for i, row in df_test.iterrows():
            img_path = os.path.join("classification_dataset", row["image_path"])
            if not os.path.exists(img_path):
                continue
            
            # 数值特征归一化
            csv_raw = row[feature_cols].values.astype(np.float32)
            csv_t = torch.from_numpy((csv_raw - train_mean) / train_std).unsqueeze(0).to(device)
            
            # 读取图像
            raw_img = Image.open(img_path).convert("RGB")
            tta_variants = [
                raw_img,                                # 1. 原图
                raw_img.transpose(Image.FLIP_LEFT_RIGHT), # 2. 水平翻转
                raw_img.transpose(Image.FLIP_TOP_BOTTOM),# 3. 垂直翻转
                raw_img.rotate(10),                     # 4. 旋转10度
                raw_img.rotate(-10)                     # 5. 旋转-10度
            ]
            
            tta_probs = []
            for aug_img in tta_variants:
                img_t = base_tf(aug_img).unsqueeze(0).to(device)
                logits = model(img_t, csv_t)
                tta_probs.append(F.softmax(logits, dim=1))
            
            # 平均概率融合
            avg_prob = torch.stack(tta_probs).mean(dim=0)
            y_pred.append(avg_prob.argmax(1).item())
            y_true.append(class_to_idx[row["class_name"]])
            
            if (i+1) % 50 == 0:
                print(f"已完成: {i+1}/{len(df_test)}")

    # --- 4. 结果统计与可视化 ---
    if len(y_true) > 0:
        final_acc = accuracy_score(y_true, y_pred)
        print("\n" + "*"*30)
        print(f"测试集准确率: {final_acc*100:.2f}%")
        print("*"*30)
        
        print("\n详细分类指标:")
        print(classification_report(y_true, y_pred, target_names=classes, digits=4))

        # 绘制混淆矩阵
        plt.figure(figsize=(14, 11))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=classes, yticklabels=classes)
        plt.title(f'ConvNeXt-Small Confusion Matrix (Acc: {final_acc:.4f})')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig('test.png')
        print(f"\n混淆矩阵已保存至: test.png")
    else:
        print("推理未完成，请检查图像文件路径是否正确。")

if __name__ == "__main__":
    test()





# # -*- coding: utf-8 -*-
# import os, torch, pandas as pd, numpy as np
# import torch.nn as nn
# from torchvision import transforms, models
# from PIL import Image
# from sklearn.metrics import classification_report, accuracy_score
# from collections import OrderedDict

# # ==========================================
# # 1. 模型结构定义 
# # ==========================================
# class GatedFusion(nn.Module):
#     def __init__(self, img_dim, csv_dim, out_dim):
#         super().__init__()
#         self.gate = nn.Sequential(
#             nn.Linear(img_dim + csv_dim, 512),
#             nn.GELU(),
#             nn.Linear(512, out_dim),
#             nn.Sigmoid()
#         )
#         self.img_proj = nn.Linear(img_dim, out_dim)
#         self.csv_proj = nn.Linear(csv_dim, out_dim)

#     def forward(self, img_f, csv_f):
#         combined = torch.cat([img_f, csv_f], dim=1)
#         g = self.gate(combined)
#         return g * self.img_proj(img_f) + (1 - g) * self.csv_proj(csv_f)

# class ConvNeXtV8Net(nn.Module):
#     def __init__(self, num_classes, csv_dim):
#         super().__init__()
#         self.backbone = models.convnext_small(weights=None)
#         img_feature_dim = self.backbone.classifier[2].in_features
#         self.backbone.classifier = nn.Identity() 
#         self.global_pool = nn.AdaptiveAvgPool2d(1)
        
#         self.csv_branch = nn.Sequential(
#             nn.Linear(csv_dim, 256),
#             nn.LayerNorm(256),
#             nn.GELU(),
#             nn.Linear(256, 256),
#             nn.GELU()
#         )
        
#         self.fusion = GatedFusion(img_feature_dim, 256, 512)
        
#         self.classifier = nn.Sequential(
#             nn.LayerNorm(512),
#             nn.Linear(512, 1024),
#             nn.GELU(),
#             nn.Dropout(0.5),
#             nn.Linear(1024, num_classes)
#         )

#     def forward(self, img, csv_feats):
#         img_f = self.backbone(img) 
#         img_f = self.global_pool(img_f)
#         img_f = torch.flatten(img_f, 1)
#         csv_f = self.csv_branch(csv_feats.float())
#         fused = self.fusion(img_f, csv_f)
#         return self.classifier(fused)

# # ==========================================
# # 2. 标准推理程序
# # ==========================================
# def test():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # 路径配置
#     #model_path = "best_swa.pth"
#     model_path = "best.pth" 

#     # --- 数据加载与归一化对齐 ---
#     df_b = pd.read_csv("keypoint_features.csv")
#     df_p = pd.read_csv("physical_features.csv")
#     df_all = pd.concat([df_b, df_p], axis=1)
#     df_all['split'] = df_all['split'].astype(str).str.strip()
    
#     feature_cols = ["num_kp1", "num_kp2", "is_left_hand", "is_right_hand", "is_hard_sample", 
#                     "kp1_between_kp2", "kp1_left_of_kp2", "kp1_right_of_kp2", "ridge_density", "contrast", "cx", "cy"]
    
#     # 获取训练集均值标准差
#     df_train = df_all[df_all['split'] == 'train']
#     train_mean = df_train[feature_cols].values.mean(axis=0).astype(np.float32)
#     train_std = (df_train[feature_cols].values.std(axis=0) + 1e-6).astype(np.float32)
    
#     classes = sorted(df_all["class_name"].unique())
#     class_to_idx = {c: i for i, c in enumerate(classes)}
#     df_test = df_all[df_all['split'] == 'test'].reset_index(drop=True)

#     # --- 模型初始化 ---
#     model = ConvNeXtV8Net(len(classes), 12).to(device)
#     if os.path.exists(model_path):
#         state_dict = torch.load(model_path, map_location=device)
#         new_state_dict = OrderedDict()
#         for k, v in state_dict.items():
#             if k == "n_averaged": continue
#             name = k.replace("module.", "")
#             new_state_dict[name] = v
#         model.load_state_dict(new_state_dict)
#         model.eval()
#         print(f"模型加载成功: {model_path}")
#     else:
#         print("找不到权重文件！")
#         return

#     # 标准推理变换 (仅 Resize 和归一化)
#     test_tf = transforms.Compose([
#         transforms.Resize((512, 512)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#     ])

#     y_true, y_pred = [], []

#     print(f"正在进行标准推理... 样本数: {len(df_test)}")
#     with torch.no_grad():
#         for i, row in df_test.iterrows():
#             img_path = os.path.join("classification_dataset", row["image_path"])
#             if not os.path.exists(img_path): continue
            
#             # 特征预处理
#             csv_raw = row[feature_cols].values.astype(np.float32)
#             csv_t = torch.from_numpy((csv_raw - train_mean) / train_std).unsqueeze(0).to(device)
            
#             # 图像预处理 (仅单次推理)
#             img = Image.open(img_path).convert("RGB")
#             img_t = test_tf(img).unsqueeze(0).to(device)
            
#             # 预测
#             logits = model(img_t, csv_t)
#             y_pred.append(logits.argmax(1).item())
#             y_true.append(class_to_idx[row["class_name"]])
            
#             if (i+1) % 100 == 0:
#                 print(f"进度: {i+1}/{len(df_test)}")

#     # --- 结果评估 ---
#     if len(y_true) > 0:
#         acc = accuracy_score(y_true, y_pred)
#         print("\n" + "="*40)
#         print(f"标准测试集准确率 : {acc*100:.2f}%")
#         print("="*40)
#         print(classification_report(y_true, y_pred, target_names=classes, digits=4))
#     else:
#         print("未能获取有效的测试数据结果。")

# if __name__ == "__main__":
#     test()

