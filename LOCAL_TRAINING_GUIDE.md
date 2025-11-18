# 号码牌识别本地训练完整指南

本指南将引导您完成从数据准备到模型部署的完整流程。

---

## 📋 目录

1. [环境准备](#1-环境准备)
2. [数据准备](#2-数据准备)
3. [数据增强](#3-数据增强)
4. [训练模型](#4-训练模型)
5. [测试评估](#5-测试评估)
6. [模型导出](#6-模型导出)
7. [Unity集成](#7-unity集成)
8. [常见问题](#8-常见问题)

---

## 1. 环境准备

### 1.1 系统要求

- **操作系统**: Linux / Windows / macOS
- **Python**: 3.7+
- **CUDA**: 10.1+ (GPU训练推荐)
- **显存**: 至少4GB (推荐8GB+)
- **硬盘**: 至少10GB可用空间

### 1.2 安装依赖

```bash
# 克隆项目(如果还没有)
git clone https://github.com/clovaai/deep-text-recognition-benchmark.git
cd deep-text-recognition-benchmark

# 创建虚拟环境(推荐)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装PyTorch (根据您的CUDA版本选择)
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU版本
# pip install torch torchvision

# 安装其他依赖
pip install lmdb pillow nltk natsort opencv-python

# 可选: ONNX导出
pip install onnx onnxruntime

# 可选: PaddleOCR对比测试
pip install paddlepaddle-gpu paddleocr  # GPU
# pip install paddleocr  # CPU
```

### 1.3 验证安装

```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
```

---

## 2. 数据准备

### 2.1 数据格式

项目使用LMDB格式存储数据。您需要准备:

```
your_dataset/
├── images/
│   ├── bib_0001.png  (号码01)
│   ├── bib_0002.png  (号码02)
│   └── ...
└── labels.txt
```

**labels.txt 格式** (制表符分隔):
```
bib_0001.png	01
bib_0002.png	02
bib_0003.png	15
bib_0004.png	42
...
```

### 2.2 收集数据

**方法1: 使用真实号码牌照片**

1. 拍摄或收集号码牌图像
2. 裁剪出号码区域
3. 调整大小为统一尺寸(如64x32)
4. 手动标注

推荐数据量:
- **最小**: 每个号码(01-99)至少10张 = 990张
- **推荐**: 每个号码50-100张 = 5,000-10,000张
- **最佳**: 每个号码200+张,包含各种场景 = 20,000+张

**方法2: 生成合成数据**

使用提供的数据生成工具:

```bash
# 生成10000张合成号码牌图像
python bib_augmentation.py \
  --mode generate \
  --output_dir ./synthetic_bib_data \
  --num_samples 10000 \
  --font_path /path/to/font.ttf  # 可选
```

**方法3: 混合策略 (推荐)**

```bash
# 1. 生成基础合成数据
python bib_augmentation.py --mode generate --output_dir ./synthetic --num_samples 5000

# 2. 添加真实数据并增强
python bib_augmentation.py \
  --mode augment \
  --input_dir ./real_images \
  --output_dir ./augmented_real \
  --num_aug 10

# 3. 合并数据
mkdir -p ./combined_data
cp ./synthetic/*.png ./combined_data/
cp ./augmented_real/*.png ./combined_data/
cat ./synthetic/labels.txt ./augmented_real/labels.txt > ./combined_data/labels.txt
```

### 2.3 划分训练/验证集

```bash
# 使用提供的脚本
python split_dataset.py \
  --data_dir ./combined_data \
  --train_ratio 0.9 \
  --output_dir ./split_data
```

或手动划分:

```bash
mkdir -p split_data/train split_data/val

# 90% 训练, 10% 验证
# (需要编写脚本或手动划分)
```

### 2.4 转换为LMDB格式

```bash
# 训练集
python create_lmdb_dataset.py \
  --inputPath ./split_data/train \
  --gtFile ./split_data/train/labels.txt \
  --outputPath ./data_lmdb/training

# 验证集
python create_lmdb_dataset.py \
  --inputPath ./split_data/val \
  --gtFile ./split_data/val/labels.txt \
  --outputPath ./data_lmdb/validation
```

---

## 3. 数据增强

### 3.1 离线增强(推荐)

在训练前增强数据:

```bash
# 演示所有增强效果
python bib_augmentation.py \
  --mode demo \
  --demo_image ./sample_bib.png \
  --output_dir ./aug_demo

# 批量增强现有图像
python bib_augmentation.py \
  --mode augment \
  --input_dir ./original_images \
  --output_dir ./augmented_images \
  --num_aug 5  # 每张图生成5个变体
```

### 3.2 在线增强

修改 `dataset.py` 添加实时增强(已在代码中实现)。

### 3.3 推荐增强策略

针对运动场景:

```python
# 优先级排序:
1. 运动模糊 (最重要)
2. 旋转/角度变化
3. 亮度/对比度调整
4. 透视变换
5. 部分遮挡
```

---

## 4. 训练模型

### 4.1 快速开始

使用优化的配置直接训练:

```bash
# 方法1: 使用提供的脚本
chmod +x train_bib_optimized.sh
./train_bib_optimized.sh

# 方法2: 手动执行
CUDA_VISIBLE_DEVICES=0 python train.py \
  --train_data ./data_lmdb/training \
  --valid_data ./data_lmdb/validation \
  --select_data bib_numbers \
  --batch_ratio 1.0 \
  --Transformation None \
  --FeatureExtraction VGG \
  --SequenceModeling None \
  --Prediction CTC \
  --character '0123456789' \
  --imgH 32 \
  --imgW 64 \
  --batch_max_length 2 \
  --num_iter 50000 \
  --valInterval 500 \
  --batch_size 256 \
  --exp_name bib_recognition
```

### 4.2 配置说明

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `--Transformation` | None | 如果号码牌角度固定 |
| `--FeatureExtraction` | VGG | 轻量级,速度快 |
| `--SequenceModeling` | None | 只有2位数字,不需要 |
| `--Prediction` | CTC | 比Attention快 |
| `--character` | '0123456789' | 只用数字 |
| `--imgH` | 32 | 高度 |
| `--imgW` | 64 | 宽度(2位数字) |
| `--batch_size` | 256 | 根据显存调整 |
| `--num_iter` | 50000 | 总训练迭代数 |

### 4.3 监控训练

训练日志保存在 `./saved_models/{exp_name}/log_train.txt`:

```bash
# 实时查看训练日志
tail -f ./saved_models/bib_recognition/log_train.txt

# 使用TensorBoard(需要添加)
# tensorboard --logdir ./saved_models/bib_recognition
```

### 4.4 恢复训练

```bash
python train.py \
  ... (其他参数同上) \
  --saved_model ./saved_models/bib_recognition/iter_10000.pth \
  --exp_name bib_recognition_continue
```

---

## 5. 测试评估

### 5.1 基本测试

```bash
python test.py \
  --eval_data ./data_lmdb/validation \
  --Transformation None \
  --FeatureExtraction VGG \
  --SequenceModeling None \
  --Prediction CTC \
  --character '0123456789' \
  --imgH 32 \
  --imgW 64 \
  --batch_max_length 2 \
  --saved_model ./saved_models/bib_recognition/best_accuracy.pth
```

### 5.2 使用约束解码测试

```bash
python test_with_constraints.py \
  --eval_data ./data_lmdb/validation \
  --saved_model ./saved_models/bib_recognition/best_accuracy.pth \
  --use_constraint \
  --min_number 1 \
  --max_number 99
```

### 5.3 对比PaddleOCR

```bash
# 测试PaddleOCR
python test_paddleocr.py \
  --mode batch \
  --image_dir ./split_data/val \
  --gt_file ./split_data/val/labels.txt \
  --output paddleocr_results.json

# 对比两个模型
python test_paddleocr.py \
  --mode compare \
  --image_dir ./split_data/val \
  --gt_file ./split_data/val/labels.txt \
  --current_results current_model_results.json
```

---

## 6. 模型导出

### 6.1 导出为ONNX

```bash
python export_onnx.py \
  --model_path ./saved_models/bib_recognition/best_accuracy.pth \
  --output_path ./models/bib_recognition.onnx \
  --imgH 32 \
  --imgW 64 \
  --character '0123456789' \
  --Transformation None \
  --FeatureExtraction VGG \
  --SequenceModeling None \
  --Prediction CTC \
  --create_guide
```

### 6.2 测试ONNX模型

```bash
# 需要先安装onnxruntime
pip install onnxruntime-gpu  # GPU
# pip install onnxruntime  # CPU

python test_onnx.py \
  --onnx_path ./models/bib_recognition.onnx \
  --test_image ./test_images/bib_42.png
```

---

## 7. Unity集成

### 7.1 准备工作

1. 将 `bib_recognition.onnx` 导入Unity项目
2. 安装Unity Barracuda包
3. 查看 `UNITY_INTEGRATION_GUIDE.md` 详细说明

### 7.2 快速集成

```csharp
// 1. 创建BibRecognition.cs脚本
// 2. 复制UNITY_INTEGRATION_GUIDE.md中的代码
// 3. 在Unity中挂载到GameObject
// 4. 设置模型资源引用
```

### 7.3 性能优化

- 使用GPU Worker (ComputePrecompiled)
- 降低推理频率 (如每3帧识别一次)
- 使用多帧投票提高准确率

---

## 8. 常见问题

### Q1: 训练时显存不足

**解决方案:**
```bash
# 减小batch size
--batch_size 128  # 或更小

# 使用梯度累积
--grad_accum_steps 2
```

### Q2: 准确率不理想

**检查清单:**
- [ ] 数据质量: 是否包含各种场景?
- [ ] 数据量: 是否足够(推荐5000+)?
- [ ] 数据平衡: 每个号码样本数是否均衡?
- [ ] 增强策略: 是否模拟了运动模糊?
- [ ] 训练轮数: 是否训练充分?

**改进方法:**
```bash
# 1. 增加数据
python bib_augmentation.py --mode generate --num_samples 20000

# 2. 尝试更强的模型
--FeatureExtraction ResNet  # 替换VGG
--SequenceModeling BiLSTM   # 添加序列建模

# 3. 调整学习率
--lr 0.5  # 降低学习率
```

### Q3: 推理速度慢

**优化方法:**
1. 使用轻量配置: None-VGG-None-CTC
2. 减小输入尺寸: `--imgW 48` (如果可接受)
3. ONNX导出 + ONNX Runtime优化
4. 模型量化 (INT8)

### Q4: Unity集成报错

**常见错误:**
- 模型格式不支持: 使用opset 11或12
- 输入维度不匹配: 检查图像预处理
- 字符映射错误: 确保与训练时一致

---

## 🎯 完整训练流程示例

```bash
# ============ 完整流程 ============

# 1. 生成数据
python bib_augmentation.py --mode generate --output_dir ./data --num_samples 10000

# 2. 转换为LMDB
python create_lmdb_dataset.py \
  --inputPath ./data \
  --gtFile ./data/labels.txt \
  --outputPath ./data_lmdb/training

# 3. 训练模型
./train_bib_optimized.sh

# 4. 测试模型
python test.py \
  --eval_data ./data_lmdb/validation \
  --saved_model ./saved_models/bib_recognition/best_accuracy.pth \
  --Transformation None \
  --FeatureExtraction VGG \
  --SequenceModeling None \
  --Prediction CTC \
  --character '0123456789'

# 5. 导出ONNX
python export_onnx.py \
  --model_path ./saved_models/bib_recognition/best_accuracy.pth \
  --output_path bib_recognition.onnx \
  --create_guide

# 6. Unity集成
# 参考 UNITY_INTEGRATION_GUIDE.md
```

---

## 📚 相关资源

- [项目GitHub](https://github.com/clovaai/deep-text-recognition-benchmark)
- [论文](https://arxiv.org/abs/1904.01906)
- [Unity Barracuda文档](https://docs.unity3d.com/Packages/com.unity.barracuda@latest)
- [PaddleOCR文档](https://github.com/PaddlePaddle/PaddleOCR)

---

## ✅ 训练检查清单

在开始训练前,确保:

- [ ] 已安装所有依赖
- [ ] CUDA正常工作 (GPU训练)
- [ ] 数据已转换为LMDB格式
- [ ] 验证集已准备
- [ ] 训练脚本配置正确
- [ ] 有足够的磁盘空间保存模型
- [ ] 已设置实验名称 (`--exp_name`)

训练完成后:

- [ ] 检查准确率是否满足需求
- [ ] 测试推理速度
- [ ] 导出ONNX模型
- [ ] 在Unity中测试集成
- [ ] 在真实场景中验证

---

**祝训练顺利! 🚀**
