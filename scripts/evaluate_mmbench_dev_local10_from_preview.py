#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
使用你已经通过 preview_mmb_cn_datasets.py 下载的 10 张图片，对 MMBench-cn/dev 做离线抽样评估。
- 仅使用 cn/dev parquet 获取问题、选项与答案（离线）
- 图片从本地目录读取，默认命名 dev_{i}.jpg（与预览脚本一致）
- 使用本地多模态模型（默认 Qwen2.5-VL）进行 multiple-choice 预测
- 输出 CSV/JSONL 便于人工核查（包含题干、选项、GT、预测、图片本地路径）

运行示例：
  python evaluate_mmbench_dev_local10_from_preview.py \
      --model_path /mnt/data/Qwen2.5-VL-3B-Instruct \
      --parquet /mnt/data/MMBench/cn/dev-00000-of-00001.parquet \
      --image_dir ./mmb_preview_imgs \
      --index_list 0,1,2,3,4,5,6,7,8,9 \
      --out_dir ./sample10_eval_out

如需改变图片命名模板（默认 dev_{i}.jpg），可加：
      --image_tpl "dev_{i}.jpg"
"""

import os
import re
import io
import csv
import json
import argparse
from typing import List, Dict, Any, Optional, Tuple

import torch
import pandas as pd
from PIL import Image

# ------------------------------
# 工具与解析
# ------------------------------
def safe_mkdir(p: str): os.makedirs(p, exist_ok=True)

def normalize_letter(s: str) -> str:
    """将 'a'/'A.'/'选A' 等解析成标准 'A'，否则返回空串"""
    m = re.search(r"\b([A-Fa-f])\b", (s or "").strip())
    return m.group(1).upper() if m else ""

def extract_mc_fields(row: Dict[str, Any]) -> Tuple[str, List[str], str, str, str]:
    """
    从一条样本中提取问题、选项、答案（字母）、类别、难度。
    兼容一些可选字段名。
    """
    q = row.get("question", "") or row.get("q", "")
    # 选项：优先 A/B/C/D；否则尝试 options/choices（有些版本把多行文本放一起）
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
        # 某些版本给“答案文本”，尝试在选项中匹配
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
    # 兜底：若模型输出了选项文本
    for i, opt in enumerate(options):
        if opt and (str(opt) in s):
            return chr(ord("A") + i)
    return ""

# ------------------------------
# 模型加载（Qwen2.5-VL 系）
# ------------------------------
def load_model_and_processor(model_path: str):
    import transformers as tf
    print(f"[Transformers] {tf.__version__}")
    processor = tf.AutoProcessor.from_pretrained(model_path, use_fast=False, trust_remote_code=True)

    # 先尝试较新的接口；失败则回退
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
# 评测主过程（只看给定的 index_list）
# ------------------------------
@torch.inference_mode()
def evaluate_indices_dev(
    model, processor,
    df: pd.DataFrame,
    image_dir: str,
    image_tpl: str,
    indices: List[int],
    out_dir: str,
    max_new_tokens: int = 64
):
    safe_mkdir(out_dir)
    jsonl_path = os.path.join(out_dir, "results_sample.jsonl")
    csv_path   = os.path.join(out_dir, "results_sample.csv")

    correct = 0
    total   = 0

    with open(jsonl_path, "w", encoding="utf-8") as fjsonl, open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        cw = csv.writer(fcsv)
        cw.writerow([
            "index","is_correct","gt","pred","category","difficulty",
            "question","options","image_path","raw_response"
        ])

        for i in indices:
            if i < 0 or i >= len(df):
                print(f"[跳过] index {i} 超出范围（0~{len(df)-1}）")
                continue

            row = df.iloc[i].to_dict()
            q, options, gt, category, difficulty = extract_mc_fields(row)
            if not options:
                print(f"[警告] index {i} 未解析到选项，跳过")
                continue

            # 本地图片路径：与 preview 脚本一致（默认 dev_{i}.jpg）
            # 预览脚本保存方式参考：save_path = os.path.join(OUT_DIR, f"{SPLIT}_{i}.jpg")
            # 其中 SPLIT="dev"。如有改动，请通过 --image_tpl 指定。:contentReference[oaicite:1]{index=1}
            img_name = image_tpl.format(i=i)
            img_path = os.path.join(image_dir, img_name)
            if not os.path.exists(img_path):
                print(f"[缺图] {img_path} 不存在，跳过该样本")
                continue

            image = Image.open(img_path).convert("RGB")
            prompt = build_prompt(q, options)

            # 构造 Qwen-VL 聊天模板：一张图 + 文本
            msgs = [{"role": "user", "content": [{"type":"image"}, {"type":"text","text":prompt}]}]

            text = processor.apply_chat_template(msgs, add_generation_prompt=True)
            inputs = processor(text=text, images=image, return_tensors="pt").to(model.device)

            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            out_ids = out_ids[:, inputs["input_ids"].shape[1]:]
            resp = processor.batch_decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            pred = parse_resp_to_letter(resp, options)

            is_correct = (pred == gt) if gt else False
            correct += int(is_correct)
            total   += 1

            rec = {
                "index": i,
                "is_correct": is_correct,
                "gt": gt, "pred": pred,
                "category": category, "difficulty": difficulty,
                "question": q, "options": options,
                "image_path": img_path,
                "raw_response": resp.strip(),
            }
            fjsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cw.writerow([
                i, int(is_correct), gt, pred, category, difficulty,
                q, " | ".join(map(str, options)), img_path, resp.strip()
            ])

    acc = (correct / total) if total > 0 else 0.0
    print(f"\n评测完成：有效样本 {total}，正确 {correct}，Acc = {acc:.4f}")
    print(f"CSV  : {csv_path}")
    print(f"JSONL: {jsonl_path}")

# ------------------------------
# CLI
# ------------------------------
def main():
    ap = argparse.ArgumentParser("Evaluate selected dev samples with local images (from preview script)")
    ap.add_argument("--model_path", type=str, required=True, help="本地多模态模型路径（如 Qwen2.5-VL-3B-Instruct）")
    ap.add_argument("--parquet",    type=str, required=True, help="cn/dev parquet 文件路径")
    ap.add_argument("--image_dir",  type=str, default="./mmb_preview_imgs", help="preview 保存图片的目录")
    ap.add_argument("--image_tpl",  type=str, default="dev_{i}.jpg", help="图片命名模板，使用 {i} 作为索引占位")
    ap.add_argument("--index_list", type=str, default="0,1,2,3,4,5,6,7,8,9", help="要评估的样本索引，逗号分隔")
    ap.add_argument("--out_dir",    type=str, default="./sample_eval_out")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    # 读 dev parquet（完全离线）
    if not os.path.exists(args.parquet):
        raise FileNotFoundError(f"找不到 parquet：{args.parquet}")
    df = pd.read_parquet(args.parquet)

    # 加载模型与处理器（本地）
    model, processor = load_model_and_processor(args.model_path)

    # 解析 index 列表
    indices = [int(x) for x in args.index_list.split(",") if x.strip() != ""]

    # 执行评测
    out_dir = os.path.join(args.out_dir, "cn_dev_from_preview")
    evaluate_indices_dev(
        model, processor, df,
        image_dir=args.image_dir,
        image_tpl=args.image_tpl,
        indices=indices,
        out_dir=out_dir,
        max_new_tokens=args.max_new_tokens
    )

if __name__ == "__main__":
    main()
