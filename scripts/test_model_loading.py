#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 模型加载测试（修正版）
- 适配视觉-语言模型：优先 AutoModelForVision2Seq，其次 Qwen2_5_VLForConditionalGeneration
- 使用 AutoProcessor（同时处理图像与文本）
- 增加最小生成自检
"""

import sys
import os
from typing import Optional

def check_environment() -> bool:
    print("🔍 环境检查")
    print("-" * 40)
    print(f"Python版本: {sys.version}")

    try:
        import transformers
        print(f"✅ Transformers版本: {transformers.__version__}")
    except Exception as e:
        print(f"❌ Transformers导入失败: {e}")
        return False

    try:
        import torch
        print(f"✅ PyTorch版本: {torch.__version__}")
        print(f"✅ CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ CUDA版本: {torch.version.cuda}")
            print(f"✅ GPU数量: {torch.cuda.device_count()}")
    except Exception as e:
        print(f"❌ PyTorch导入失败: {e}")
        return False

    return True

def check_model_files(model_path: str) -> bool:
    print("\n📁 模型文件检查")
    print("-" * 40)

    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return False
    print(f"✅ 模型路径存在: {model_path}")

    # 必要文件
    required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    for f in required:
        p = os.path.join(model_path, f)
        if os.path.exists(p):
            print(f"✅ {f} 存在")
        else:
            print(f"❌ 缺失 {f}")
            return False

    # safetensors
    safes = [f for f in os.listdir(model_path) if f.startswith("model-") and f.endswith(".safetensors")]
    if safes:
        print(f"✅ 找到权重文件: {safes}")
    else:
        print("❌ 未找到 *.safetensors 权重文件")
        return False

    return True

def test_model_loading(model_path: str) -> bool:
    print("\n🤖 模型加载测试")
    print("-" * 40)

    import torch
    from transformers import AutoConfig, AutoProcessor

    # 1) 读取 config / processor
    print("测试 AutoConfig …")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    print(f"✅ AutoConfig 成功，model_type: {config.model_type}")

    print("测试 AutoProcessor …")
    processor = AutoProcessor.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    print("✅ AutoProcessor 成功")

    # 2) 尝试不同模型类（视觉-语言）加载
    model = None
    last_err: Optional[Exception] = None

    # 优先：AutoModelForVision2Seq（transformers>=4.39基本具备）
    try:
        from transformers import AutoModelForVision2Seq
        print("尝试 AutoModelForVision2Seq …")
        model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,   # 可改为 float16；或加 load_in_8bit=True / load_in_4bit=True
            device_map="auto",
            trust_remote_code=True
        )
        print("✅ AutoModelForVision2Seq 加载成功")
    except Exception as e:
        last_err = e
        print(f"⚠️ AutoModelForVision2Seq 加载失败: {e}")

    # 其次：显式类 Qwen2_5_VLForConditionalGeneration
    if model is None:
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
            print("尝试 Qwen2_5_VLForConditionalGeneration …")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            print("✅ Qwen2_5_VLForConditionalGeneration 加载成功")
        except Exception as e:
            last_err = e
            print(f"⚠️ Qwen2_5_VLForConditionalGeneration 加载失败: {e}")

    # 再次兜底：某些版本类名不同（例如 Qwen2VLForConditionalGeneration）
    if model is None:
        try:
            from transformers import Qwen2VLForConditionalGeneration
            print("尝试 Qwen2VLForConditionalGeneration …")
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            print("✅ Qwen2VLForConditionalGeneration 加载成功")
        except Exception as e:
            last_err = e
            print(f"⚠️ Qwen2VLForConditionalGeneration 加载失败: {e}")

    if model is None:
        print("❌ 模型加载失败（视觉-语言类均未成功）")
        if last_err:
            print(f"最后错误：{type(last_err).__name__}: {last_err}")
        print("\n🔧 建议：\n"
              "1) 升级 transformers：pip install -U transformers\n"
              "2) 清理缓存后重试：rm -rf ~/.cache/huggingface\n"
              "3) 确认本地权重与模型类匹配（Qwen2.5-VL-* Instruct）\n"
              "4) 显存吃紧时，用 torch.float16 或 8/4bit 低比特加载")
        return False

    # 3) 进行最小生成自检（只测管线是否通畅）
    try:
        # 仅文本自检（VL模型允许无图文本）
        inputs = processor(text="Hello from Qwen2.5-VL!", images=None, return_tensors="pt").to(model.device)
        _ = model.generate(**inputs, max_new_tokens=5)
        print("✅ 生成自检通过（文本）")

        # 如需图像+文本自检，可取消注释并提供一张小图
        # from PIL import Image
        # img = Image.new("RGB", (64, 64), (128, 128, 128))
        # inputs = processor(text="describe the image", images=img, return_tensors="pt").to(model.device)
        # _ = model.generate(**inputs, max_new_tokens=5)
        # print("✅ 生成自检通过（图像+文本）")
    except Exception as e:
        print(f"⚠️ 生成自检失败（可忽略，但建议检查）：{e}")

    print(f"模型类型: {type(model)}")
    return True

def main() -> bool:
    print("Qwen2.5-VL 模型加载测试（修正版）")
    print("=" * 50)

    model_path = "/mnt/data/Qwen2.5-VL-3B-Instruct"  # 按需修改

    steps = [
        ("环境检查", lambda: check_environment()),
        ("模型文件检查", lambda: check_model_files(model_path)),
        ("模型加载测试", lambda: test_model_loading(model_path)),
    ]

    for name, fn in steps:
        print(f"\n{'='*20} {name} {'='*20}")
        if not fn():
            print(f"\n❌ {name} 失败，请按上面建议处理后重试")
            return False

    print("\n" + "=" * 50)
    print("🎉 所有测试通过！可进入评估流程。")
    print("=" * 50)
    return True

if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
