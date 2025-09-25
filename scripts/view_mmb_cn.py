import os
import pandas as pd

def preview_parquet(file_path, num_samples=10):
    """读取 parquet 文件并打印前 num_samples 条样本"""
    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return
    
    print(f"\n正在读取: {file_path}")
    df = pd.read_parquet(file_path)

    # 打印前几行完整内容
    print("\n===== 原始数据预览 =====")
    print(df.head(num_samples))

    # 如果包含 question / answer / 选项列，额外打印简化版
    expected_cols = ["question", "answer", "A", "B", "C", "D"]
    if all(col in df.columns for col in expected_cols):
        print("\n===== 关键字段预览 =====")
        for i in range(min(num_samples, len(df))):
            row = df.iloc[i]
            print(f"\n样本 {i}:")
            print(f"  Q: {row['question']}")
            print(f"  A: {row['A']}")
            print(f"  B: {row['B']}")
            print(f"  C: {row['C']}")
            print(f"  D: {row['D']}")
            print(f"  正确答案: {row['answer']}")

if __name__ == "__main__":
    base_dir = "/mnt/data/MMBench/cn/"
    dev_file = os.path.join(base_dir, "dev-00000-of-00001.parquet")
    test_file = os.path.join(base_dir, "test-00000-of-00001.parquet")

    preview_parquet(dev_file, num_samples=10)
    preview_parquet(test_file, num_samples=10)
