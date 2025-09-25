#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试本地 MMBench/cn 数据集
"""

import os
import pandas as pd
from PIL import Image

def test_local_mmbench(data_dir: str = "/mnt/data/MMbench/cn/"):
    """测试本地 MMBench/cn 数据集"""
    print("🧪 测试本地 MMBench/cn 数据集")
    print("=" * 50)
    
    # 检查目录是否存在
    if not os.path.exists(data_dir):
        print(f"❌ 数据集目录不存在: {data_dir}")
        return False
    
    print(f"✅ 数据集目录存在: {data_dir}")
    
    # 查找 parquet 文件
    parquet_files = []
    for file in os.listdir(data_dir):
        if file.endswith('.parquet'):
            parquet_files.append(os.path.join(data_dir, file))
    
    if not parquet_files:
        print(f"❌ 在 {data_dir} 中未找到 parquet 文件")
        return False
    
    print(f"✅ 找到 {len(parquet_files)} 个 parquet 文件")
    
    # 测试第一个 parquet 文件
    parquet_file = parquet_files[0]
    print(f"📁 测试文件: {parquet_file}")
    
    try:
        # 读取 parquet 文件
        df = pd.read_parquet(parquet_file)
        print(f"✅ 文件读取成功，包含 {len(df)} 行数据")
        
        # 显示列信息
        print(f"📊 数据列: {list(df.columns)}")
        
        # 测试前几个样本
        test_samples = min(3, len(df))
        print(f"\n🔍 测试前 {test_samples} 个样本...")
        
        for i in range(test_samples):
            row = df.iloc[i]
            print(f"\n--- 样本 {i} ---")
            
            # 显示基本信息
            for col in ['question', 'options', 'answer', 'category', 'difficulty']:
                if col in row:
                    value = row[col]
                    if isinstance(value, str) and len(value) > 50:
                        value = value[:50] + "..."
                    print(f"{col}: {value}")
            
            # 测试图像
            if 'image' in row and row['image'] is not None:
                image = row['image']
                if hasattr(image, 'convert'):
                    image = image.convert('RGB')
                    print(f"image: PIL Image ({image.size})")
                else:
                    print(f"image: {type(image)}")
            else:
                print("image: 无图像数据")
        
        print(f"\n🎉 数据集测试通过！")
        print(f"总样本数: {len(df)}")
        print(f"可用列: {list(df.columns)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 读取 parquet 文件失败: {e}")
        return False

def main():
    success = test_local_mmbench()
    
    if success:
        print("\n✅ 本地数据集测试通过！")
        print("现在可以运行离线评估了：")
        print("python scripts/evaluate_mmbench_single_offline.py --index 0")
    else:
        print("\n❌ 本地数据集测试失败！")
        print("请检查数据集路径和文件格式")
    
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
