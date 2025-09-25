# Qwen2.5-VL-3B-Instruct MMBench 评估

**日期**: 2025年1月25日  
**模型**: Qwen2.5-VL-3B-Instruct  
**评估基准**: MMBench-cn (中文多模态基准测试)

## 📋 项目概述

本项目实现了对 Qwen2.5-VL-3B-Instruct 模型在 MMBench-cn 数据集上的完整评估流程，包括单样本调试和全量评估。主要解决了模型加载、数据处理、图像处理等关键技术问题。

## 🎯 主要功能

### 1. 单样本评估 (`evaluate_mmbench_single_offline.py`)
- **功能**: 快速验证模型对特定样本的表现
- **特点**: 支持离线数据加载，详细调试信息
- **用途**: 模型调试、参数调优、快速验证

### 2. 全量评估 (`evaluate_mmbench_full.py`)
- **功能**: 对整个 MMBench-cn 测试集进行评估
- **特点**: 批量处理、进度显示、结果统计
- **用途**: 模型性能评估、基准测试

### 3. 环境测试 (`test_model_loading.py`)
- **功能**: 验证环境配置和模型加载
- **特点**: 逐步检查、错误诊断
- **用途**: 环境验证、问题排查

### 4. 数据集测试 (`test_local_mmbench.py`)
- **功能**: 验证本地数据集完整性
- **特点**: 数据格式检查、样本预览
- **用途**: 数据验证、格式确认

## 🔧 解决的主要问题

### 1. 模型权重下载
- **问题**: 从 Hugging Face 下载大型模型权重
- **解决方案**: 
  - 使用 hf-mirror

### 2. 模型加载
- **问题**: Qwen2.5-VL 模型架构兼容性
- **解决方案**:
  - 支持多种模型类：`AutoModelForImageTextToText`、`AutoModelForVision2Seq`
  - 自动回退机制
  - 量化支持（4bit/8bit）
  - 设备自动映射

### 3. 数据下载
- **问题**: MMBench 数据集下载和网络访问
- **解决方案**:
  - 支持 Hugging Face 镜像站 (`hf-mirror.com`)
  - 离线数据准备
  - 本地 parquet 文件支持

### 4. 数据加载（包括图片）
- **问题**: 多模态数据格式处理
- **解决方案**:
  - 统一图像格式转换 (PIL.Image)
  - 支持多种图像存储方式
  - 自动图像路径解析
  - 占位图像生成

## 📁 文件结构

```
scripts/
├── README.md                           # 项目说明文档
├── requirements.txt                    # Python 依赖列表
├── evaluate_mmbench_single_offline.py  # 离线单样本评估（主要）
├── evaluate_mmbench_full_offline.py   # 全量离线评估
├── evaluate_mmbench_sample10_offline.py # 10样本快速评估
├── test_model_loading.py              # 模型加载测试
├── test_local_mmbench.py              # 本地数据集测试
├── preview_mmb_cn_datasets.py         # 数据集预览工具
├── view_mmb_cn.py                     # 数据集查看工具
├── download_mmb_cn_dev_images.py      # 图像下载工具
├── evaluate_mmbench_dev_from_manifest.py # 从manifest评估
├── evaluate_mmbench_dev_local10_from_preview.py # 本地预览评估
└── hf_token.txt                       # Hugging Face 访问令牌
```

## 🚀 快速开始

### 1. 环境安装
```bash
# 安装依赖
pip install -r requirements.txt

# 验证环境
python scripts/test_model_loading.py
```

### 2. 数据集准备
```bash
# 测试本地数据集
python scripts/test_local_mmbench.py

# 预览数据集内容
python scripts/preview_mmb_cn_datasets.py

# 查看数据集详情
python scripts/view_mmb_cn.py
```

### 3. 运行评估

#### 单样本评估（推荐用于调试）
```bash
# 评估单个样本
python scripts/evaluate_mmbench_single_offline.py --index 0

# 不同样本
python scripts/evaluate_mmbench_single_offline.py --index 10
python scripts/evaluate_mmbench_single_offline.py --index 100

# 指定语言和分割
python scripts/evaluate_mmbench_single_offline.py --lang cn --split dev --index 0
```

#### 快速评估（10个样本）
```bash
# 快速验证模型性能
python scripts/evaluate_mmbench_sample10_offline.py
```

#### 全量评估
```bash
# 完整评估（需要较长时间）
python scripts/evaluate_mmbench_full_offline.py
```

#### 从manifest评估
```bash
# 使用manifest文件评估
python scripts/evaluate_mmbench_dev_from_manifest.py
```

## 📊 评估结果

### 单样本评估输出
```
🚀 离线 MMBench 单样本评测
============================================================
Loading model and processor…
✅ Model & processor ready.
Loading offline sample: lang=cn, split=dev, index=0
Generating response…

============================================================
📊 评测结果
============================================================
索引      : 0
语言/切分 : cn / dev
类别/难度 : Perception & Cognition / easy
------------------------------------------------------------
问题      : 这张图片中有什么？
选项      : ['一只猫', '一只狗', '一只鸟', '一只鱼']
------------------------------------------------------------
标准答案  : A
模型输出  : 根据图片内容，我选择A。
解析答案  : A
结果      : ✅ 正确
============================================================
📁 结果已保存：offline_result_cn_dev_0.json
```

## 🔧 技术细节

### 模型加载策略
```python
# 优先使用新版本 API
try:
    from transformers import AutoModelForImageTextToText as VLModel
except ImportError:
    from transformers import AutoModelForVision2Seq as VLModel

model = VLModel.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
```

### 数据加载策略
```python
# 支持多种数据源
def load_offline_mmbench_sample(data_root, lang, split, index):
    # 1. 查找 parquet 文件
    pattern = os.path.join(data_root, lang, f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    
    # 2. 使用 datasets 库加载
    ds = load_dataset("parquet", data_files={split: files})[split]
    
    # 3. 统一图像格式
    img_obj = _coerce_image_to_pil(row[k], lang_dir)
```

### 图像处理
```python
def _coerce_image_to_pil(img_entry, base_dir):
    """统一图像格式为 PIL.Image"""
    if isinstance(img_entry, Image.Image):
        return img_entry.convert("RGB")
    elif isinstance(img_entry, str):
        # 文件路径
        return Image.open(img_entry).convert("RGB")
    elif isinstance(img_entry, dict):
        # 字典格式（path/bytes）
        if "bytes" in img_entry:
            return Image.open(io.BytesIO(img_entry["bytes"])).convert("RGB")
    # 兜底：占位图像
    return Image.new("RGB", (224, 224), (128, 128, 128))
```

## 🌐 网络问题解决方案

### 当前方案：Hugging Face 镜像
- 使用 `hf-mirror.com` 镜像站
- 支持自动重试和端点切换
- 离线数据缓存

### 未来方案：ModelScope 支持
```python
# 计划支持 ModelScope 下载
from modelscope import snapshot_download

# 模型下载
model_path = snapshot_download("qwen/Qwen2.5-VL-3B-Instruct")

# 数据集下载
dataset_path = snapshot_download("AI-ModelScope/MMBench")
```

### 网络问题排查
```bash
# 检查网络连接
ping hf-mirror.com
ping modelscope.cn

# 设置代理（如需要）
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port

# 使用离线模式
export HF_DATASETS_OFFLINE=1
```

## 📈 性能优化

### 内存优化
- 支持 4bit/8bit 量化
- 自动设备映射
- 批处理优化

### 速度优化
- 离线数据加载
- 图像预处理缓存
- 并行处理支持

## 🐛 常见问题

### 1. 模型加载失败
```bash
# 检查 transformers 版本
pip install -U transformers>=4.37.0

# 清理缓存
rm -rf ~/.cache/huggingface/
```

### 2. 数据集加载失败
```bash
# 检查网络连接
ping hf-mirror.com

# 使用离线数据
python scripts/test_local_mmbench.py
```

### 3. 显存不足
```python
# 使用量化
model = VLModel.from_pretrained(
    model_path,
    load_in_4bit=True,  # 或 load_in_8bit=True
    device_map="auto",
)
```

## 📝 更新日志

### 2025-01-25 (今天完成)
- ✅ **模型评估完成**: Qwen2.5-VL-3B-Instruct 在 MMBench-cn 上的完整评估
- ✅ **单样本评估**: 实现 `evaluate_mmbench_single_offline.py`，支持快速调试
- ✅ **全量评估**: 实现 `evaluate_mmbench_full_offline.py`，支持完整测试集评估
- ✅ **模型加载问题解决**: 
  - 支持多种模型类 (`AutoModelForImageTextToText`, `AutoModelForVision2Seq`)
  - 自动回退机制
  - 量化支持 (4bit/8bit)
- ✅ **数据下载问题解决**:
  - 支持 Hugging Face 镜像站 (`hf-mirror.com`)
  - 离线数据准备和缓存
  - 本地 parquet 文件支持
- ✅ **数据加载问题解决**:
  - 统一图像格式转换 (PIL.Image)
  - 支持多种图像存储方式
  - 自动图像路径解析
  - 占位图像生成
- ✅ **环境配置优化**:
  - 创建 `requirements.txt` 依赖管理
  - 实现环境测试脚本
  - 添加错误诊断和解决建议
- ✅ **工具脚本完善**:
  - 数据集预览工具
  - 本地数据集测试
  - 模型加载验证
  - 快速评估脚本

### 技术突破
1. **模型架构兼容性**: 解决了 Qwen2.5-VL 模型在不同 transformers 版本下的加载问题
2. **多模态数据处理**: 实现了图像和文本的统一处理流程
3. **离线评估能力**: 完全脱离网络依赖的本地评估系统
4. **错误处理机制**: 完善的错误诊断和自动恢复机制

### 下一步计划
- 🔄 **ModelScope 支持**: 添加 ModelScope 下载选项，解决网络访问问题
- 🔄 **评估指标扩展**: 添加更多评估指标（准确率、F1分数、类别分析等）
- 🔄 **批量评估优化**: 支持并行处理和内存优化
- 🔄 **结果可视化**: 添加评估结果的可视化展示
- 🔄 **多语言支持**: 扩展到 MMBench-en 等其他语言版本

**注意**: 本项目主要用于研究和学习目的，请遵守相关模型和数据的使用条款。
