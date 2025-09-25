#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
整集 MMBench-cn/dev 离线评估（使用 manifest_dev.csv 中的本地图片）
- 读取 parquet 获取题干/选项/答案
- 读取 manifest_dev.csv 获取每个样本的本地图片路径（支持多图）
- 默认用第一张图评估；可加 --all_images 启用多数投票
- 产出 overall accuracy、按 category 分组精度、CSV/JSONL 明细
"""

import os
import re
import csv
import json
import argparse
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple

import torch
import pandas as pd
from PIL import Image

# ---------- 公用工具 ----------
def safe_mkdir(p: str): os.makedirs(p, exist_ok=True)

def normalize_letter(s: str) -> str:
    m = re.search(r"\b([A-Fa-f])\b", (s or "").strip())
    return m.group(1).upper() if m else ""

def extract_mc_fields(row: Dict[str, Any]) -> Tuple[str, List[str], str, str, str]:
    q = row.get("question", "") or row.get("q", "")
    options = []
    abcd = [row.get(x) for x in ["A","B","C","D"] if x in row]
    if abcd and any(x is not None for x in abcd):
        options = [x for x in abcd if x is not None]
    else:
        opts = row.get("options", None) or row.get("choices", None)
        if isinstance(opts, str):
            tmp = []
            for line in opts.strip().splitlines():
                m = re.match(r"\s*[A-Fa-f][\.\)]\s*(.*)", line)
                if m: tmp.append(m.group(1).strip())
            if tmp: options = tmp
        elif isinstance(opts, (list, tuple)):
            options = list(opts)

    raw_ans = (row.get("answer", "") or "").strip()
    gt = normalize_letter(raw_ans)
    if not gt and options:
        for i, opt in enumerate(options):
            if opt and (opt.strip() == raw_ans or raw_ans in str(opt)):
                gt = chr(ord("A") + i)
                break

    category = row.get("category", row.get("capability", "Unknown"))
    difficulty = row.get("difficulty", "Unknown")
    return q, options, gt, category, difficulty

def build_prompt(q: str, options: List[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    labeled = [f"{letters[i]}. {options[i]}" for i in range(min(len(options), 6))]
    return (
        "你将看到一张图片和一个选择题。请只输出最终选项字母（如 A/B/C/D），不要输出多余解释。\n\n"
        f"问题：{q}\n"
        "选项：\n" + "\n".join(labeled)
    )

def parse_resp_to_letter(resp: str, options: List[str]) -> str:
    s = (resp or "").strip()
    m = re.search(r"\b([A-Fa-f])\b", s)
    if m: return m.group(1).upper()
    for i, opt in enumerate(options):
        if opt and (str(opt) in s):
            return chr(ord("A") + i)
    return ""

# ---------- 模型加载（Qwen2.5-VL 系） ----------
def load_model_and_processor(model_path: str):
    import transformers as tf
    print(f"[Transformers] {tf.__version__}")
    processor = tf.AutoProcessor.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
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

@torch.inference_mode()
def model_predict_letter(model, processor, image: Image.Image, q: str, options: List[str], max_new_tokens: int) -> str:
    prompt = build_prompt(q, options)
    msgs = [{"role": "user", "content": [{"type":"image"}, {"type":"text","text":prompt}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)
    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out_ids = out_ids[:, inputs["input_ids"].shape[1]:]
    resp = processor.batch_decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return parse_resp_to_letter(resp, options), resp

# ---------- 主评测（manifest 驱动） ----------
def load_manifest(manifest_path: str) -> Dict[int, List[str]]:
    """
    读取 download 脚本生成的 manifest_dev.csv：
    列包含：index, saved_files(分号分隔), question, A, B, C, D, answer
    返回：index -> [本地图片路径...]
    """
    mapping: Dict[int, List[str]] = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                idx = int(row["index"])
            except Exception:
                continue
            files = [p for p in (row.get("saved_files","") or "").split(";") if p]
            mapping[idx] = files
    return mapping

@torch.inference_mode()
def evaluate_from_manifest(
    model, processor,
    df: pd.DataFrame,
    manifest_map: Dict[int, List[str]],
    out_dir: str,
    use_all_images: bool = False,
    max_new_tokens: int = 64
):
    safe_mkdir(out_dir)
    jsonl_path = os.path.join(out_dir, "results_dev.jsonl")
    csv_path   = os.path.join(out_dir, "results_dev.csv")

    correct = 0
    total = 0
    per_cat = defaultdict(lambda: {"corr":0, "tot":0})

    with open(jsonl_path, "w", encoding="utf-8") as fjsonl, open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        cw = csv.writer(fcsv)
        cw.writerow([
            "index","is_correct","gt","pred","category","difficulty",
            "question","options","image_paths","raw_responses"
        ])

        for i in range(len(df)):
            row = df.iloc[i].to_dict()
            q, options, gt, category, difficulty = extract_mc_fields(row)
            if not options:
                continue

            img_paths = manifest_map.get(i, [])
            if not img_paths:
                # 若 manifest 缺失该样本，跳过
                continue

            preds = []
            raw_resps = []
            if use_all_images:
                for p in img_paths:
                    if not os.path.exists(p): 
                        continue
                    image = Image.open(p).convert("RGB")
                    pred, resp = model_predict_letter(model, processor, image, q, options, max_new_tokens)
                    if pred:
                        preds.append(pred)
                    raw_resps.append({"path": p, "resp": resp})
                # 多数投票；平票回退第一张图的预测
                if preds:
                    maj = Counter(preds).most_common()
                    if len(maj) >= 2 and maj[0][1] == maj[1][1]:
                        # 平票时用第一张图再跑一次
                        first_path = img_paths[0]
                        if os.path.exists(first_path):
                            image = Image.open(first_path).convert("RGB")
                            maj_pred, _ = model_predict_letter(model, processor, image, q, options, max_new_tokens)
                            pred = maj_pred or maj[0][0]
                        else:
                            pred = maj[0][0]
                    else:
                        pred = maj[0][0]
                else:
                    pred = ""
            else:
                # 仅第一张图
                first_path = img_paths[0]
                if not os.path.exists(first_path): 
                    continue
                image = Image.open(first_path).convert("RGB")
                pred, resp = model_predict_letter(model, processor, image, q, options, max_new_tokens)
                raw_resps = [{"path": first_path, "resp": resp}]

            is_correct = (pred == gt) if gt else False
            correct += int(is_correct)
            total += 1
            per_cat[category]["tot"] += 1
            per_cat[category]["corr"] += int(is_correct)

            rec = {
                "index": i,
                "is_correct": is_correct,
                "gt": gt, "pred": pred,
                "category": category, "difficulty": difficulty,
                "question": q, "options": options,
                "image_paths": img_paths,
                "raw_responses": raw_resps,
            }
            fjsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cw.writerow([
                i, int(is_correct), gt, pred, category, difficulty,
                q, " | ".join(map(str, options)),
                ";".join(img_paths),
                json.dumps(raw_resps, ensure_ascii=False)
            ])

    acc = (correct / total) if total > 0 else 0.0
    print(f"\nDone. Samples={total}, Correct={correct}, Acc={acc:.4f}")
    # 分组准确率
    print("\nPer-Category Accuracy:")
    for cat, st in sorted(per_cat.items(), key=lambda x: -x[1]["tot"]):
        a = (st["corr"]/st["tot"]) if st["tot"]>0 else 0.0
        print(f"  {cat:30s}  {a:.4f}  ({st['corr']}/{st['tot']})")

    print(f"\nCSV  : {csv_path}")
    print(f"JSONL: {jsonl_path}")

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser("Evaluate MMBench-cn/dev from manifest (local images)")
    ap.add_argument("--model_path", required=True, help="本地多模态模型（如 /mnt/data/Qwen2.5-VL-3B-Instruct）")
    ap.add_argument("--parquet", required=True, help="cn/dev parquet 路径")
    ap.add_argument("--manifest", default="/mnt/data/MMBench/cn/manifest_dev.csv", help="manifest_dev.csv 路径")
    ap.add_argument("--out_dir", default="./dev_eval_out", help="评估结果输出目录")
    ap.add_argument("--all_images", action="store_true", help="若一题多图，使用全部图片多数投票")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    if not os.path.exists(args.parquet):
        raise FileNotFoundError(args.parquet)
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(args.manifest)

    # 读取数据与映射
    df = pd.read_parquet(args.parquet)
    manifest_map = load_manifest(args.manifest)

    # 模型
    model, processor = load_model_and_processor(args.model_path)

    # 评估
    out_dir = os.path.join(args.out_dir, "cn_dev_manifest")
    evaluate_from_manifest(
        model, processor, df, manifest_map,
        out_dir=out_dir,
        use_all_images=args.all_images,
        max_new_tokens=args.max_new_tokens
    )

if __name__ == "__main__":
    main()
