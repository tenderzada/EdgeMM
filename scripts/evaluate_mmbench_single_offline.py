#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线 MMBench 单样本评估（完整可运行版）
- 从本地 parquet 加载（无需网络与 BuilderConfig）
- 支持 --data_root、--lang(cn/en)、--split(dev/test)、--index
- 适配 Qwen2.5-VL：AutoModelForImageTextToText / AutoModelForVision2Seq
"""

import os, io, glob, re, json, argparse
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from datasets import load_dataset


# ------------------------------
# 工具：将各种 image 表达统一为 PIL.Image
# ------------------------------
def _coerce_image_to_pil(img_entry: Any, base_dir: str) -> Image.Image:
    """将本地路径 / bytes / PIL / dict 等统一转成 PIL.Image"""
    if isinstance(img_entry, Image.Image):
        return img_entry.convert("RGB")

    if isinstance(img_entry, (list, tuple)) and img_entry:
        return _coerce_image_to_pil(img_entry[0], base_dir)

    if isinstance(img_entry, str):
        p = img_entry if os.path.isabs(img_entry) else os.path.join(base_dir, img_entry)
        if os.path.exists(p):
            return Image.open(p).convert("RGB")

    if isinstance(img_entry, dict):
        # 常见键：path / bytes / url（离线不下）
        p = img_entry.get("path")
        if p:
            p = p if os.path.isabs(p) else os.path.join(base_dir, p)
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
        if "bytes" in img_entry:
            return Image.open(io.BytesIO(img_entry["bytes"])).convert("RGB")

    # 兜底占位图，防止流程中断（用于调试；真实评测请保证有本地图像）
    return Image.new("RGB", (224, 224), (128, 128, 128))


# ------------------------------
# 数据加载（完全离线，本地 parquet）
# ------------------------------
def load_offline_mmbench_sample(
    data_root: str, lang: str, split: str, index: int
) -> Dict[str, Any]:
    """
    data_root: 本地数据根目录，例如 /mnt/data/MMbench
    lang: 'cn' / 'en'
    split: 'dev' / 'test'
    index: 样本索引
    """
    lang_dir = os.path.join(data_root, lang)
    pattern = os.path.join(lang_dir, f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到 parquet：{pattern}")

    # 使用 parquet 加载器构建一个名为 split 的数据集
    ds = load_dataset("parquet", data_files={split: files})[split]
    if index < 0 or index >= len(ds):
        raise IndexError(f"索引越界：{index} / {len(ds)}")

    row = ds[int(index)]

    # question
    question = row.get("question", "") or row.get("q", "")

    # options：可能是 list，也可能是 "A. ...\nB. ...\n..." 的字符串
    options = row.get("options", None)
    if options is None:
        options = row.get("choices", None)
    if isinstance(options, str):
        # 解析为列表
        # 兼容 "A. xxx\nB. yyy\n..." 或 "A) xxx\nB) yyy..."
        opts = []
        for line in options.strip().splitlines():
            m = re.match(r"\s*[A-Da-d][\.\)]\s*(.*)", line)
            if m:
                opts.append(m.group(1).strip())
        if opts:
            options = opts
    if not isinstance(options, (list, tuple)):
        options = list(options) if options is not None else []

    # answer：可能是 'A'/'B' 或 文本
    answer = (row.get("answer", "") or "").strip()

    # category / difficulty（可能没有）
    category = row.get("category", row.get("capability", "Unknown"))
    difficulty = row.get("difficulty", "Unknown")

    # image：尝试多个常见字段
    image_fields_try = (
        "image",
        "image_path",
        "image_file",
        "img_path",
        "image_path_or_paths",
    )
    img_obj: Optional[Image.Image] = None
    for k in image_fields_try:
        if k in row and row[k]:
            img_obj = _coerce_image_to_pil(row[k], lang_dir)
            break
    if img_obj is None:
        img_obj = Image.new("RGB", (224, 224), (128, 128, 128))

    return {
        "question": question,
        "options": list(options),
        "answer": answer,
        "category": category,
        "difficulty": difficulty,
        "image": img_obj,
        "index": index,
    }


# ------------------------------
# 模型与处理器加载（适配 Qwen2.5-VL）
# ------------------------------
def load_model_and_processor(model_path: str):
    import transformers as tf

    print(f"Transformers version: {tf.__version__}")
    # 读取配置仅用于日志
    try:
        config = tf.AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        print(f"Model type: {getattr(config, 'model_type', 'n/a')}")
    except Exception as e:
        print(f"⚠️ 读取配置失败（忽略）：{e}")

    # 处理器（图像+文本）
    processor = tf.AutoProcessor.from_pretrained(
        model_path, use_fast=False, trust_remote_code=True
    )

    # 模型：优先用新类名 AutoModelForImageTextToText
    try:
        from transformers import AutoModelForImageTextToText as VLModel
    except Exception:
        from transformers import AutoModelForVision2Seq as VLModel  # 兼容旧版

    model = VLModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,           # 新版参数名；显存紧张可改 torch.float16
        device_map="auto",
        trust_remote_code=True,
    )
    return model, processor


# ------------------------------
# 提示构造与答案解析
# ------------------------------
def format_prompt(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    """构造 Qwen-VL 风格消息：一张图 + 选择题文本"""
    opts = sample["options"]
    letters = ["A", "B", "C", "D", "E", "F"]
    labeled = [f"{letters[i]}. {opts[i]}" for i in range(min(len(opts), len(letters)))]

    prompt = (
        "你将看到一张图片和一个选择题。请只输出最终选项字母（如 A/B/C/D），不要输出多余解释。\n\n"
        f"问题：{sample['question']}\n"
        "选项：\n" + "\n".join(labeled)
    )

    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def parse_response(resp: str, options: List[str]) -> str:
    """从模型自由文本中解析 A/B/C/D；若未命中字母，再尝试匹配选项文本片段"""
    s = (resp or "").strip()
    # 1) 直接命中字母
    m = re.search(r"\b([A-Fa-f])\b", s)
    if m:
        return m.group(1).upper()
    # 2) 按选项文本尝试回推字母
    for i, opt in enumerate(options):
        if opt and (opt in s):
            return chr(ord("A") + i)
    return ""


# ------------------------------
# 主流程
# ------------------------------
def main():
    ap = argparse.ArgumentParser("Offline MMBench single-sample evaluation")
    ap.add_argument("--model_path", type=str, default="/mnt/data/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--data_root",  type=str, default="/mnt/data/MMbench")
    ap.add_argument("--lang",       type=str, default="cn", choices=["cn", "en"])
    ap.add_argument("--split",      type=str, default="dev", choices=["dev", "test"])
    ap.add_argument("--index",      type=int, default=0)
    args = ap.parse_args()

    print("🚀 离线 MMBench 单样本评测")
    print("=" * 60)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型路径不存在：{args.model_path}")
    if not os.path.exists(args.data_root):
        raise FileNotFoundError(f"数据根目录不存在：{args.data_root}")

    print("Loading model and processor…")
    model, processor = load_model_and_processor(args.model_path)
    print("✅ Model & processor ready.")

    print(f"Loading offline sample: lang={args.lang}, split={args.split}, index={args.index}")
    sample = load_offline_mmbench_sample(args.data_root, args.lang, args.split, args.index)

    # 构造输入
    messages = format_prompt(sample)
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=sample["image"], return_tensors="pt").to(model.device)

    # 生成
    print("Generating response…")
    out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    out_ids = out_ids[:, inputs["input_ids"].shape[1]:]
    resp = processor.batch_decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    # 解析与对比
    parsed = parse_response(resp, sample["options"])
    gt = (sample["answer"] or "").strip()
    is_correct = (parsed == gt) if gt else False

    # 展示
    print("\n" + "=" * 60)
    print("📊 评测结果")
    print("=" * 60)
    print(f"索引      : {args.index}")
    print(f"语言/切分 : {args.lang} / {args.split}")
    print(f"类别/难度 : {sample.get('category','Unknown')} / {sample.get('difficulty','Unknown')}")
    print("-" * 60)
    print(f"问题      : {sample['question']}")
    print(f"选项      : {sample['options']}")
    print("-" * 60)
    print(f"标准答案  : {gt or '(未提供)'}")
    print(f"模型输出  : {resp.strip()}")
    print(f"解析答案  : {parsed or '(未解析到)'}")
    print(f"结果      : {'✅ 正确' if is_correct else '❌ 错误或无GT'}")
    print("=" * 60)

    # 保存 JSON
    result = {
        "lang": args.lang,
        "split": args.split,
        "index": args.index,
        "question": sample["question"],
        "options": sample["options"],
        "ground_truth": gt,
        "model_response": resp.strip(),
        "parsed_answer": parsed,
        "is_correct": is_correct,
        "category": sample.get("category", "Unknown"),
        "difficulty": sample.get("difficulty", "Unknown"),
    }
    out_path = f"offline_result_{args.lang}_{args.split}_{args.index}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"📁 结果已保存：{out_path}")


if __name__ == "__main__":
    main()
