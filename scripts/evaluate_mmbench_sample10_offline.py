#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线抽样 10 条 MMBench 评测并落盘（含题目、选项、答案、模型输出、图像链接/本地路径）
- 不依赖在线 BuilderConfig；直接用 parquet 文件
- 自动从样本里提取 image_url_or_urls / image_url / path 等，便于人工核查
"""

import os, io, glob, re, json, csv, argparse, random
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


# ------------------------------
# 工具函数
# ------------------------------
def set_seed(seed: Optional[int] = None):
    if seed is None: return
    import numpy as np
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_mkdir(p: str): os.makedirs(p, exist_ok=True)

def normalize_letter(s: str) -> str:
    m = re.search(r"\b([A-Fa-f])\b", (s or "").strip())
    return m.group(1).upper() if m else ""

def listify(x):
    if x is None: return []
    if isinstance(x, (list, tuple)): return list(x)
    return [x]


# ------------------------------
# 图像处理：把各种 image 表达转为 PIL；同时提取“链接/路径”给人工核查
# ------------------------------
def coerce_image_and_links(img_entry: Any, base_dir: str) -> Tuple[Image.Image, Dict[str, Any]]:
    """返回 PIL.Image 以及 links/meta（本地路径、URL 列表、占位图标记）"""
    meta = {"image_status": "placeholder", "image_local_path": None, "image_urls": []}

    # dict 中常见键：path, bytes, image_url_or_urls, image_url(s)
    if isinstance(img_entry, dict):
        # URL / URLs
        if "image_url_or_urls" in img_entry:
            meta["image_urls"] = listify(img_entry["image_url_or_urls"])
        elif "image_urls" in img_entry:
            meta["image_urls"] = listify(img_entry["image_urls"])
        elif "image_url" in img_entry:
            meta["image_urls"] = listify(img_entry["image_url"])

        # 本地路径
        if "path" in img_entry and img_entry["path"]:
            p = img_entry["path"]
            p = p if os.path.isabs(p) else os.path.join(base_dir, p)
            if os.path.exists(p):
                meta["image_local_path"] = p
                meta["image_status"] = "local"
                return Image.open(p).convert("RGB"), meta

        # 纯字节
        if "bytes" in img_entry:
            meta["image_status"] = "bytes"
            return Image.open(io.BytesIO(img_entry["bytes"])).convert("RGB"), meta

    # 直接是 PIL
    if isinstance(img_entry, Image.Image):
        meta["image_status"] = "pil"
        return img_entry.convert("RGB"), meta

    # 直接是路径字符串
    if isinstance(img_entry, str):
        p = img_entry if os.path.isabs(img_entry) else os.path.join(base_dir, img_entry)
        if os.path.exists(p):
            meta["image_local_path"] = p
            meta["image_status"] = "local"
            return Image.open(p).convert("RGB"), meta

    # 列表 / 元组：取第一个
    if isinstance(img_entry, (list, tuple)) and img_entry:
        return coerce_image_and_links(img_entry[0], base_dir)

    # 兜底占位图（便于流程跑通，但会标记为 placeholder）
    return Image.new("RGB", (224, 224), (128, 128, 128)), meta


# ------------------------------
# 数据加载（离线 parquet）
# ------------------------------
def load_mmbench_parquet(data_root: str, lang: str, split: str):
    lang_dir = os.path.join(data_root, lang)
    pattern = os.path.join(lang_dir, f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到 parquet：{pattern}")
    ds = load_dataset("parquet", data_files={split: files})[split]
    return ds, lang_dir


def extract_sample(row: Dict[str, Any], base_dir: str) -> Dict[str, Any]:
    """抽取必要字段 + 图像 PIL 和链接信息"""
    q = row.get("question", "") or row.get("q", "")

    options = row.get("options", None) or row.get("choices", None)
    if isinstance(options, str):
        opts = []
        for line in options.strip().splitlines():
            m = re.match(r"\s*[A-Fa-f][\.\)]\s*(.*)", line)
            if m: opts.append(m.group(1).strip())
        if opts: options = opts
    if not isinstance(options, (list, tuple)):
        options = list(options) if options is not None else []
    options = list(options)

    raw_ans = (row.get("answer", "") or "").strip()
    gt = normalize_letter(raw_ans)
    if not gt and options:
        # 有些版本给的是答案文本
        for i, opt in enumerate(options):
            if opt and (opt.strip() == raw_ans or raw_ans in opt):
                gt = chr(ord("A") + i); break

    category = row.get("category", row.get("capability", "Unknown"))
    difficulty = row.get("difficulty", "Unknown")

    # 多种可能的图像字段
    image_fields = ("image", "image_path", "image_file", "img_path", "image_path_or_paths")
    image, link_meta = None, {"image_status":"placeholder","image_local_path":None,"image_urls":[]}
    for k in image_fields:
        if k in row and row[k]:
            image, link_meta = coerce_image_and_links(row[k], base_dir)
            break
    if image is None:
        image = Image.new("RGB", (224, 224), (128, 128, 128))

    return {
        "question": q,
        "options": options,
        "answer": gt,  # A/B/C/…
        "category": category,
        "difficulty": difficulty,
        "image": image,
        "image_meta": link_meta,
    }


# ------------------------------
# 模型与处理器加载（Qwen2.5-VL）
# ------------------------------
def load_model_and_processor(model_path: str):
    import transformers as tf
    print(f"Transformers: {tf.__version__}")

    processor = tf.AutoProcessor.from_pretrained(model_path, use_fast=False, trust_remote_code=True)

    # 优先新版；不可用时回退旧版
    model = None
    try:
        from transformers import AutoModelForImageTextToText as VLModel
        model = VLModel.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    except Exception:
        from transformers import AutoModelForVision2Seq as VLModelOld
        try:
            model = VLModelOld.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        except TypeError:
            model = VLModelOld.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    return model, processor


# ------------------------------
# 构造提示 & 解析答案
# ------------------------------
def build_prompt(q: str, options: List[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    labeled = [f"{letters[i]}. {options[i]}" for i in range(min(len(options), 6))]
    return (
        "你将看到一张图片和一个选择题。请只输出最终选项字母（如 A/B/C/D），不要输出多余解释。\n\n"
        f"问题：{q}\n"
        "选项：\n" + "\n".join(labeled)
    )

def messages_for_qwen_vl(prompt: str) -> List[Dict[str, Any]]:
    return [{"role": "user", "content": [{"type":"image"}, {"type":"text","text":prompt}]}]

def parse_resp_to_letter(resp: str, options: List[str]) -> str:
    s = (resp or "").strip()
    m = re.search(r"\b([A-Fa-f])\b", s)
    if m: return m.group(1).upper()
    for i, opt in enumerate(options):
        if opt and (opt in s):
            return chr(ord("A") + i)
    return ""


# ------------------------------
# 抽样 10 条评测
# ------------------------------
@torch.inference_mode()
def evaluate_sample10(
    model, processor, ds, base_dir: str, out_dir: str, num_samples: int = 10, seed: int = 42,
    max_new_tokens: int = 64
):
    safe_mkdir(out_dir)
    jsonl_path = os.path.join(out_dir, "results_sample10.jsonl")
    csv_path   = os.path.join(out_dir, "results_sample10.csv")

    N = len(ds)
    idxs = list(range(N))
    random.Random(seed).shuffle(idxs)
    idxs = idxs[:num_samples]

    with open(jsonl_path, "w", encoding="utf-8") as fjsonl, open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        cw = csv.writer(fcsv)
        cw.writerow([
            "index","is_correct","gt","pred",
            "category","difficulty",
            "question","options",
            "image_status","image_local_path","image_urls",
            "raw_response"
        ])

        correct = 0
        for i in tqdm(idxs, ncols=100, desc="Evaluating sample10"):
            row = ds[int(i)]
            sample = extract_sample(row, base_dir)

            prompt = build_prompt(sample["question"], sample["options"])
            msgs   = messages_for_qwen_vl(prompt)

            text = processor.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = processor(text=text, images=sample["image"], return_tensors="pt").to(model.device)
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            out_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            resp = processor.batch_decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            pred = parse_resp_to_letter(resp, sample["options"])

            gt = sample["answer"]
            is_correct = (pred == gt) if gt else False
            correct += int(is_correct)

            rec = {
                "index": i,
                "is_correct": is_correct,
                "gt": gt, "pred": pred,
                "category": sample["category"], "difficulty": sample["difficulty"],
                "question": sample["question"], "options": sample["options"],
                "image_status": sample["image_meta"]["image_status"],
                "image_local_path": sample["image_meta"]["image_local_path"],
                "image_urls": sample["image_meta"]["image_urls"],
                "raw_response": resp.strip(),
            }
            fjsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cw.writerow([
                i, int(is_correct), gt, pred,
                sample["category"], sample["difficulty"],
                sample["question"], " | ".join(map(str, sample["options"])),
                sample["image_meta"]["image_status"],
                sample["image_meta"]["image_local_path"] or "",
                ";".join(sample["image_meta"]["image_urls"]) if sample["image_meta"]["image_urls"] else "",
                resp.strip()
            ])

    print(f"\n📁 JSONL: {jsonl_path}")
    print(f"📁 CSV  : {csv_path}")
    print("✅ 抽样评测完成。请打开 CSV/JSONL 人工核查。")


# ------------------------------
# CLI
# ------------------------------
def main():
    ap = argparse.ArgumentParser("Evaluate 10 MMBench samples offline (with links)")
    ap.add_argument("--model_path", type=str, default="/mnt/data/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--data_root",  type=str, default="/mnt/data/MMbench")
    ap.add_argument("--lang",       type=str, default="cn", choices=["cn","en"])
    ap.add_argument("--split",      type=str, default="dev", choices=["dev","test"])
    ap.add_argument("--num_samples", type=int, default=10)
    ap.add_argument("--seed",       type=int, default=42)
    ap.add_argument("--output_dir", type=str, default="./sample10_out")
    args = ap.parse_args()

    set_seed(args.seed)
    safe_mkdir(args.output_dir)

    print(f"lang={args.lang} split={args.split} num_samples={args.num_samples}")
    model, processor = load_model_and_processor(args.model_path)
    ds, base_dir = load_mmbench_parquet(args.data_root, args.lang, args.split)
    print(f"数据条数：{len(ds)}")

    out_dir = os.path.join(args.output_dir, f"{args.lang}_{args.split}")
    evaluate_sample10(model, processor, ds, base_dir, out_dir, num_samples=args.num_samples, seed=args.seed)


if __name__ == "__main__":
    main()
