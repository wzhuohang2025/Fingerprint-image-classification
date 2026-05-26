# -*- coding: utf-8 -*-
import os, torch, time, pandas as pd, numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from PIL import Image

# ==========================================
# 1. 增强型数据数据集 
# ==========================================
class FingerprintDatasetV8(Dataset):
    def __init__(self, base_csv, physical_csv, image_dir, split, class_to_idx=None, scaler=None):
        df_b = pd.read_csv(base_csv)
        df_p = pd.read_csv(physical_csv)
        df = pd.concat([df_b, df_p], axis=1)
        
        df['split'] = df['split'].astype(str).str.strip()
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.image_dir = image_dir
        
        self.feature_cols = ["num_kp1", "num_kp2", "is_left_hand", "is_right_hand",
                            "is_hard_sample", "kp1_between_kp2", "kp1_left_of_kp2", "kp1_right_of_kp2",
                            "ridge_density", "contrast", "cx", "cy"]
        
        raw_features = self.df[self.feature_cols].apply(pd.to_numeric).values
        if split == 'train':
            self.mean = raw_features.mean(axis=0)
            self.std = raw_features.std(axis=0) + 1e-6
            self.scaler = {'mean': self.mean, 'std': self.std}
        else:
            self.mean = scaler['mean']
            self.std = scaler['std']
            self.scaler = scaler
            
        self.csv_features = ((raw_features - self.mean) / self.std).astype(np.float32)
        
        if class_to_idx is None:
            unique_classes = sorted(df["class_name"].unique())
            self.class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        else:
            self.class_to_idx = class_to_idx

        if split == 'train':
            self.tf = transforms.Compose([
                transforms.Resize((512, 512)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((512, 512)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(self.image_dir, row["image_path"])).convert("RGB")
        return self.tf(img), torch.from_numpy(self.csv_features[idx]), self.class_to_idx[row["class_name"]]

# ==========================================
# 2. 网络结构 (ConvNeXt-Small + Gated Fusion)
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
        self.backbone = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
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
# 3. 训练主程序 (Batch Size = 24)
# ==========================================
def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1, bby1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
    bbx2, bby2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 24  
    
    train_set = FingerprintDatasetV8("keypoint_features.csv", "physical_features.csv", "classification_dataset", "train")
    val_set = FingerprintDatasetV8("keypoint_features.csv", "physical_features.csv", "classification_dataset", "val", 
                                   class_to_idx=train_set.class_to_idx, scaler=train_set.scaler)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    model = ConvNeXtV8Net(len(train_set.class_to_idx), 12).to(device)
    swa_model = AveragedModel(model)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.05) # 略微调低 LR 适配较小 Batch
    
    # CosineWarmup
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    swa_start = 100
    swa_scheduler = SWALR(optimizer, swa_lr=1e-5)

    print(f"训练启动 | Batch: {BATCH_SIZE} | Res: 512 | Device: RTX 4090")
    
    best_acc = 0.0
    for epoch in range(1, 161):
        start_time = time.time()
        model.train()
        t_loss, t_total = 0, 0
        
        for imgs, csvs, labels in train_loader:
            imgs, csvs, labels = imgs.to(device), csvs.to(device), labels.to(device)
            
            # CutMix 增强
            if np.random.rand() < 0.5:
                lam = np.random.beta(1.0, 1.0)
                rand_index = torch.randperm(imgs.size()[0]).to(device)
                bbx1, bby1, bbx2, bby2 = rand_bbox(imgs.size(), lam)
                imgs[:, :, bbx1:bbx2, bby1:bby2] = imgs[rand_index, :, bbx1:bbx2, bby1:bby2]
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (imgs.size()[-1] * imgs.size()[-2]))
                
                out = model(imgs, csvs)
                loss = criterion(out, labels) * lam + criterion(out, labels[rand_index]) * (1. - lam)
            else:
                out = model(imgs, csvs)
                loss = criterion(out, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            t_loss += loss.item() * imgs.size(0)
            t_total += imgs.size(0)

        # 验证
        model.eval()
        v_corr, v_total = 0, 0
        with torch.no_grad():
            for imgs, csvs, labels in val_loader:
                imgs, csvs, labels = imgs.to(device), csvs.to(device), labels.to(device)
                out = model(imgs, csvs)
                v_corr += (out.argmax(1) == labels).sum().item()
                v_total += imgs.size(0)
        
        if epoch > swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        v_acc = v_corr / v_total
        print(f"Epoch [{epoch:>3}/160] | Loss: {t_loss/t_total:.4f} | V_Acc: {v_acc:.4f} | Time: {time.time()-start_time:.1f}s")

        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), "best.pth")
            print(f"保存最高准确率模型: {best_acc:.4f}")

    # SWA
    # print("\n执行 SWA 更新...")
    # update_bn(train_loader, swa_model, device=device)
    # torch.save(swa_model.state_dict(), "best_v8_swa_convnext_b24.pth")
    # print("训练圆满完成。")

if __name__ == "__main__":
    train()