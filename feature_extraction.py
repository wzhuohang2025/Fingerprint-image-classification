# -*- coding: utf-8 -*-
import cv2
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

def extract_physical_features(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return [0.5, 0.0, 0.5, 0.5] # 默认值
    
    img = cv2.resize(img, (224, 224))
    
    # 1. 脊线密度 (Ridge Density)
    # 使用大津法二值化，计算黑色脊线占比
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ridge_density = np.sum(binary == 0) / (224 * 224)
    
    # 2. 局部纹理复杂磁 (对比度)
    contrast = img.std()
    
    # 3. 指纹重心偏移 (Centroid)
    M = cv2.moments(255 - binary)
    cx = (M["m10"] / M["m00"]) / 224.0 if M["m00"] != 0 else 0.5
    cy = (M["m01"] / M["m00"]) / 224.0 if M["m00"] != 0 else 0.5
    
    return [ridge_density, contrast, cx, cy]

def generate_new_csv():
    base_csv = "keypoint_features.csv"
    img_dir = "classification_dataset"
    df_base = pd.read_csv(base_csv)
    
    print("🧪 正在提取物理特征...")
    results = []
    for _, row in tqdm(df_base.iterrows(), total=len(df_base)):
        path = os.path.join(img_dir, row["image_path"])
        results.append(extract_physical_features(path))
    
    # 生成新的特征表
    df_physical = pd.DataFrame(results, columns=["ridge_density", "contrast", "cx", "cy"])
    
    # 保存为独立文件
    df_physical.to_csv("physical_features.csv", index=False)
    print("物理特征提取完毕，已存入: physical_features.csv")

if __name__ == "__main__":
    generate_new_csv()