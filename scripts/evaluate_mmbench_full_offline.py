#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线评测 MMBench（整套数据）
- 从本地 parquet 加载（不用 BuilderConfig，不走网络）
- 支持 cn/en、dev/test
- 支持 vanilla 与 circular 两种评测模式
- 生成总体准确率 + 按类别/难度分组准确率
- 保存逐样本结果到 JSONL，以及汇总到 JSON/CSV
"""

import os, io, glob, re, json, csv, argparse, math, time
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


# ------------------------------
# 实用函数
# ------------------------------
def set_seed(seed: Optional[int] = None):
    if seed is None:
        return
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def normalize_answer_letter(ans: str) -> str:
    """将 'a' -> 'A'；去除多余空白；只保留 A-F 中的一个字母"""
    s = (ans or "").strip()
    m = re.search(r"\b([A-Fa-f])\b", s)
    return m.group(1).upper() if m else ""


# ------------------------------
# 图片处理：将各种 image 表达统一为 PIL.Image
# ------------------------------
def _coerce_image_to_pil(img_entry: Any, base_dir: str) -> Image.Image:
    if isinstance(img_entry, Image.Image):
        return img_entry.convert("RGB")
    if isinstance(img_entry, (list, tuple)) and img_entry:
        return _coerce_image_to_pil(img_entry[0], base_dir)
    if isinstance(img_entry, str):
        p = img_entry if os.path.isabs(img_entry) else os.path.join(base_dir, img_entry)
        if os.path.exists(p):
            return Image.open(p).convert("RGB")
    if isinstance(img_entry, dict):
        p = img_entry.get("path")
        if p:
            p = p if os.path.isabs(p) else os.path.join(base_dir, p)
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
        if "bytes" in img_entry:
            return Image.open(io.BytesIO(img_entry["bytes"])).convert("RGB")
    # 兜底：占位图（真实评测建议确保本地有图）
    return Image.new("RGB", (224, 224), (128, 128, 128))


# ------------------------------
# 数据加载（离线 parquet）
# ------------------------------
def load_mmbench_dataset_offline(data_root: str, lang: str, split: str):
    """
    返回 datasets.Dataset（不走网络）
    目录结构假定：{data_root}/{lang}/{split}-*.parquet
    """
    lang_dir = os.path.join(data_root, lang)
    pattern = os.path.join(lang_dir, f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到 parquet：{pattern}")

    ds = load_dataset("parquet", data_files={split: files})[split]
    return ds, lang_dir


def extract_sample(row: Dict[str, Any], base_dir: str) -> Dict[str, Any]:
    """统一抽取：question / options(list) / answer(letter) / category / difficulty / image(PIL)"""
    # question
    question = row.get("question", "") or row.get("q", "")

    # options 可能是 list 或字符串
    options = row.get("options", None)
    if options is None:
        options = row.get("choices", None)

    if isinstance(options, str):
        # 解析格式 "A. xxx\nB. yyy ..."
        parsed = []
        for line in options.strip().splitlines():
            m = re.match(r"\s*[A-Fa-f][\.\)]\s*(.*)", line)
            if m:
                parsed.append(m.group(1).strip())
        if parsed:
            options = parsed

    if not isinstance(options, (list, tuple)):
        options = list(options) if options is not None else []
    options = list(options)

    # answer：优先字母；若是文本，尝试回推为字母（匹配选项文本）
    raw_ans = (row.get("answer", "") or "").strip()
    ans_letter = normalize_answer_letter(raw_ans)
    if not ans_letter and options:
        # 以文本匹配
        for i, opt in enumerate(options):
            if opt and (opt.strip() == raw_ans or raw_ans in opt):
                ans_letter = chr(ord("A") + i)
                break

    # 元信息
    category = row.get("category", row.get("capability", "Unknown"))
    difficulty = row.get("difficulty", "Unknown")

    # image
    image_fields_try = ("image", "image_path", "image_file", "img_path", "image_path_or_paths")
    img_obj: Optional[Image.Image] = None
    for k in image_fields_try:
        if k in row and row[k]:
            img_obj = _coerce_image_to_pil(row[k], base_dir)
            break
    if img_obj is None:
        img_obj = Image.new("RGB", (224, 224), (128, 128, 128))

    return {
        "question": question,
        "options": options,
        "answer": ans_letter,  # 统一为 A/B/C...
        "category": category,
        "difficulty": difficulty,
        "image": img_obj,
    }


# ------------------------------
# 模型与处理器加载（Qwen2.5-VL）
# ------------------------------
def load_model_and_processor(model_path: str):
    import transformers as tf
    print(f"Transformers: {tf.__version__}")

    # Processor（图像+文本）
    processor = tf.AutoProcessor.from_pretrained(
        model_path, use_fast=False, trust_remote_code=True
    )

    # 模型：优先新类名；如不可用则回退旧类名；dtype 用新版参数名
    model = None
    last_err = None
    try:
        from transformers import AutoModelForImageTextToText as VLModel
        model = VLModel.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except Exception as e:
        last_err = e
        try:
            from transformers import AutoModelForVision2Seq as VLModelOld
            # 旧版使用 torch_dtype；兼容一下
            try:
                model = VLModelOld.from_pretrained(
                    model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
                )
            except TypeError:
                model = VLModelOld.from_pretrained(
                    model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
                )
        except Exception as e2:
            raise RuntimeError(f"加载模型失败：{e}\n回退也失败：{e2}")

    return model, processor


# ------------------------------
# Prompt 构造 & 解析
# ------------------------------
def build_prompt(question: str, options: List[str]) -> str:
    letters = ["A", "B", "C", "D", "E", "F"]
    labeled = [f"{letters[i]}. {options[i]}" for i in range(min(len(options), len(letters)))]
    return (
        "你将看到一张图片和一个选择题。请只输出最终选项字母（如 A/B/C/D），不要输出多余解释。\n\n"
        f"问题：{question}\n"
        "选项：\n" + "\n".join(labeled)
    )


def messages_for_qwen_vl(prompt: str) -> List[Dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]


def parse_response_to_letter(resp: str, options: List[str]) -> str:
    s = (resp or "").strip()
    m = re.search(r"\b([A-Fa-f])\b", s)
    if m:
        return m.group(1).upper()
    # 回退：按选项文本匹配
    for i, opt in enumerate(options):
        if opt and (opt in s):
            return chr(ord("A") + i)
    return ""


# ------------------------------
# 单题推理（Vanilla/Circular）
# ------------------------------
@torch.inference_mode()
def infer_single(
    model, processor, sample: Dict[str, Any], gen_kwargs: Dict[str, Any], eval_mode: str = "vanilla"
) -> Tuple[str, Dict[str, Any]]:
    """
    返回 (pred_letter, extra_info)
    如果 circular：只在“所有旋转都答对”时返回 GT 字母，否则返回解析到的第一轮结果（便于记录）
    """
    img = sample["image"]

    def _run_once(question: str, options: List[str]) -> str:
        prompt = build_prompt(question, options)
        msgs = messages_for_qwen_vl(prompt)
        text = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=text, images=img, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, **gen_kwargs)
        out = out[:, inputs["input_ids"].shape[1]:]
        resp = processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return parse_response_to_letter(resp, options), resp

    if eval_mode == "vanilla":
        pred, resp = _run_once(sample["question"], sample["options"])
        return pred, {"resp": resp}

    # circular：对 N 个选项，做 N 次循环移位；要求每次预测都等于移位后的 GT
    options = list(sample["options"])
    n = len(options)
    gt = sample["answer"]
    if not gt or n == 0:
        pred, resp = _run_once(sample["question"], options)
        return pred, {"resp": resp, "note": "no_gt_or_empty_options"}

    gt_idx = ord(gt) - ord("A")
    preds, resps = [], []
    all_correct = True
    for k in range(n):
        # 旋转
        rotated = options[k:] + options[:k]
        # 旋转后的 GT 索引
        rotated_gt_idx = (gt_idx - k) % n
        rotated_gt = chr(ord("A") + rotated_gt_idx)
        pred_k, resp_k = _run_once(sample["question"], rotated)
        preds.append(pred_k)
        resps.append(resp_k)
        if pred_k != rotated_gt:
            all_correct = False
    # 若全部正确，返回 GT；否则返回第一轮预测，便于记录
    return (gt if all_correct else preds[0]), {"preds": preds, "resps": resps, "all_correct": all_correct}


# ------------------------------
# 评测主流程
# ------------------------------
def evaluate(
    model, processor, ds, base_dir: str, out_dir: str, eval_mode: str = "vanilla",
    max_samples: int = -1, group_keys: Tuple[str, str] = ("category", "difficulty"),
    gen_kwargs: Optional[Dict[str, Any]] = None,
):
    safe_mkdir(out_dir)
    detail_path = os.path.join(out_dir, f"details_{eval_mode}.jsonl")
    detail_fp = open(detail_path, "w", encoding="utf-8")

    total, correct = 0, 0
    group_stats: Dict[str, Dict[str, int]] = {}  # key -> {"c":x,"t":y}

    N = len(ds) if max_samples < 0 else min(max_samples, len(ds))
    pbar = tqdm(range(N), desc=f"Evaluating ({eval_mode})", ncols=100)

    for i in pbar:
        row = ds[int(i)]
        sample = extract_sample(row, base_dir)

        # 推理
        pred_letter, extra = infer_single(model, processor, sample, gen_kwargs or {}, eval_mode=eval_mode)

        # 统计
        gt = sample["answer"]
        is_correct = (pred_letter == gt) if gt else False
        total += 1
        correct += int(is_correct)

        # 分组统计
        g1 = str(sample.get(group_keys[0], "Unknown"))
        g2 = str(sample.get(group_keys[1], "Unknown"))
        key1 = f"{group_keys[0]}::{g1}"
        key2 = f"{group_keys[1]}::{g2}"
        for key in (key1, key2):
            bucket = group_stats.setdefault(key, {"c": 0, "t": 0})
            bucket["t"] += 1
            bucket["c"] += int(is_correct)

        # 写逐样本
        rec = {
            "index": i,
            "question": sample["question"],
            "options": sample["options"],
            "ground_truth": gt,
            "pred_letter": pred_letter,
            "is_correct": is_correct,
            group_keys[0]: g1,
            group_keys[1]: g2,
        }
        rec.update(extra)
        detail_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # 更新进度条
        acc_now = correct / max(total, 1)
        pbar.set_postfix_str(f"acc={acc_now:.4f}")

    detail_fp.close()

    # 汇总
    overall_acc = correct / max(total, 1)
    summary = {
        "total": total,
        "correct": correct,
        "overall_acc": overall_acc,
        "eval_mode": eval_mode,
        "by_group": {k: {"acc": v["c"] / max(v["t"], 1), "n": v["t"]} for k, v in group_stats.items()},
    }

    # 保存 JSON
    sum_json = os.path.join(out_dir, f"summary_{eval_mode}.json")
    with open(sum_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存 CSV（便于表格查看）
    sum_csv = os.path.join(out_dir, f"summary_{eval_mode}.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "acc", "n"])
        for k, v in sorted(summary["by_group"].items()):
            w.writerow([k, f"{v['acc']:.6f}", v["n"]])
        w.writerow(["__OVERALL__", f"{overall_acc:.6f}", total])

    print("\n===== 评测完成 =====")
    print(f"Overall accuracy: {overall_acc:.6f}  ({correct}/{total})")
    print(f"Details JSONL  : {detail_path}")
    print(f"Summary JSON   : {sum_json}")
    print(f"Summary CSV    : {sum_csv}")


# ------------------------------
# CLI
# ------------------------------
def main():
    ap = argparse.ArgumentParser("Offline MMBench full evaluation")
    ap.add_argument("--model_path", type=str, default="/mnt/data/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--data_root",  type=str, default="/mnt/data/MMbench")
    ap.add_argument("--lang",       type=str, default="cn", choices=["cn", "en"])
    ap.add_argument("--split",      type=str, default="dev", choices=["dev", "test"])
    ap.add_argument("--output_dir", type=str, default="./mmbench_eval_out")
    ap.add_argument("--eval_mode",  type=str, default="vanilla", choices=["vanilla", "circular"])
    ap.add_argument("--max_samples", type=int, default=-1, help="仅用于调试；<0 表示全量")
    ap.add_argument("--seed",       type=int, default=1234)
    # 生成参数
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature",    type=float, default=0.0)
    ap.add_argument("--top_p",          type=float, default=1.0)
    args = ap.parse_args()

    set_seed(args.seed)
    safe_mkdir(args.output_dir)

    print("🚀 离线 MMBench 整套评测")
    print(f"lang={args.lang}  split={args.split}  mode={args.eval_mode}")

    # 加载模型
    model, processor = load_model_and_processor(args.model_path)
    print("✅ 模型和处理器加载完成")

    # 加载数据
    ds, base_dir = load_mmbench_dataset_offline(args.data_root, args.lang, args.split)
    print(f"✅ 数据加载完成：{len(ds)} 条")

    # 生成参数
    do_sample = args.temperature > 0.0
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=do_sample,
        temperature=args.temperature if do_sample else None,
        top_p=args.top_p if do_sample else None,
    )
    # 清理 None
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    # 评测
    out_dir = os.path.join(args.output_dir, f"{args.lang}_{args.split}")
    evaluate(
        model, processor, ds, base_dir, out_dir,
        eval_mode=args.eval_mode, max_samples=args.max_samples,
        gen_kwargs=gen_kwargs,
    )


if __name__ == "__main__":
    main()
