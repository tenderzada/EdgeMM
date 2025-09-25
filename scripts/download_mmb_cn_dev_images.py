#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
修复版：下载 MMBench cn/dev 全部图片
- 自动处理 url_or_path 是 dict 的情况
- 默认命名 dev_{i}.jpg，存放到 /mnt/data/MMBench/cn/
- 生成 manifest_dev.csv
"""

import os, re, csv, sys, hashlib, argparse
from typing import List
from datasets import load_dataset, Image as HFImage
from PIL import Image

def infer_ext_from_url(url: str) -> str:
    m = re.search(r"\.(jpg|jpeg|png|webp|bmp|gif)(\?|#|$)", url, re.I)
    return "." + (m.group(1).lower() if m else "jpg")

def coerce_str(x) -> str:
    """确保返回字符串"""
    if isinstance(x, str):
        return x
    if isinstance(x, dict) and "path" in x:
        return str(x["path"])
    return str(x)

def resolve_name(strategy: str, idx: int, k: int, url_or_path, split: str) -> str:
    url_or_path = coerce_str(url_or_path)
    ext = infer_ext_from_url(url_or_path)
    if strategy == "index":
        stem = f"{split}_{idx}" if k == 0 else f"{split}_{idx}_{k}"
        return stem + ext
    elif strategy == "basename":
        base = os.path.basename(url_or_path.split("?")[0].split("#")[0]) or f"{split}_{idx}_{k}"
        if not re.search(r"\.(jpg|jpeg|png|webp|bmp|gif)$", base, re.I):
            base = base + ext
        return base
    else:  # sha1
        h = hashlib.sha1(url_or_path.encode("utf-8")).hexdigest()
        return h + ext

def detect_image_columns(ds) -> List[str]:
    return [c for c, f in ds.features.items() if isinstance(f, HFImage)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="cn")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out-dir", default="/mnt/data/MMBench/cn/", help="图片保存目录")
    ap.add_argument("--naming", choices=["index","basename","sha1"], default="index")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 加载数据
    ds = load_dataset("lmms-lab/MMBench", args.subset, split=args.split)
    img_cols = detect_image_columns(ds)
    if not img_cols:
        print("未检测到 Image 列"); sys.exit(1)
    img_col = img_cols[0]
    print("Detected image column:", img_col)

    n = len(ds)
    manifest_path = os.path.join(args.out_dir, "manifest_dev.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["index","saved_files","question","A","B","C","D","answer"])

        for i in range(n):
            ex = ds[i]
            imgs = ex[img_col]
            if not isinstance(imgs, list):
                imgs = [imgs]

            saved_files = []
            for k, im in enumerate(imgs):
                if not isinstance(im, Image.Image):
                    continue
                fname = resolve_name(args.naming, i, k, f"{args.split}_{i}", args.split)
                fpath = os.path.join(args.out_dir, fname)
                if not os.path.exists(fpath):
                    im.convert("RGB").save(fpath, quality=95)
                saved_files.append(fpath)

            cw.writerow([
                ex.get("index", i),
                ";".join(saved_files),
                ex.get("question",""),
                ex.get("A",""), ex.get("B",""), ex.get("C",""), ex.get("D",""),
                ex.get("answer","")
            ])

            if (i+1) % 100 == 0:
                print(f"[{i+1}/{n}] processed...")

    print(f"\n全部完成，共 {n} 条样本，图片保存在 {args.out_dir}")
    print(f"manifest 写入 {manifest_path}")

if __name__ == "__main__":
    main()
