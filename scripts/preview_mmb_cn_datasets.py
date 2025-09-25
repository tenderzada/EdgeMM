import os
from datasets import load_dataset
from PIL import Image

# 子集可选：cn / en / cc
SUBSET = "cn"
SPLIT = "dev"   # dev / test
OUT_DIR = "./mmb_preview_imgs"
N = 10

os.makedirs(OUT_DIR, exist_ok=True)

# 直接从 HF 拉取（若你已有本地缓存，会走本地缓存）
ds = load_dataset("lmms-lab/MMBench", SUBSET, split=SPLIT)
print(ds)

# 自动识别 Image 列
img_cols = [c for c, f in ds.features.items() if f.__class__.__name__ == "Image"]
print("Detected image columns:", img_cols)

for i in range(min(N, len(ds))):
    ex = ds[i]
    # 取第一张图（多数样本只有一张）
    img = None
    if img_cols:
        img = ex[img_cols[0]]  # 已是 PIL.Image 或数组
    else:
        # 没有显式 Image 列就跳过，只打印文本
        pass

    # 文本字段
    question = ex.get("question")
    options = [ex.get(k) for k in ["A","B","C","D"] if k in ex]
    answer = ex.get("answer")

    print(f"\n==== Sample {i} ====")
    print("Q:", question)
    for idx, opt in enumerate(options):
        print(f"{chr(65+idx)}:", opt)
    print("Answer:", answer)

    # 保存图片
    if isinstance(img, Image.Image):
        save_path = os.path.join(OUT_DIR, f"{SPLIT}_{i}.jpg")
        img.save(save_path)
        print("Saved image ->", save_path)
    else:
        print("No decodable image column found for this sample.")
