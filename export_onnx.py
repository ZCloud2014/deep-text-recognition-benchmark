"""
导出模型为ONNX格式 - 用于Unity集成
支持: PyTorch模型 -> ONNX -> Unity Barracuda
"""

import torch
import torch.nn as nn
import argparse
import os
from model import Model


class ONNXExporter:
    """ONNX模型导出器"""

    def __init__(self, opt):
        """
        Args:
            opt: 训练时使用的配置参数
        """
        self.opt = opt
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def export(self, model_path, output_path, opset_version=11):
        """
        导出模型为ONNX格式

        Args:
            model_path: PyTorch模型权重路径
            output_path: ONNX模型输出路径
            opset_version: ONNX opset版本（Unity Barracuda推荐11）

        Returns:
            导出的ONNX模型路径
        """
        print(f"[1/4] 加载模型: {model_path}")

        # 创建模型
        model = Model(self.opt)
        model = nn.DataParallel(model).to(self.device)

        # 加载权重
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()

        print(f"[2/4] 准备导出配置")
        print(f"  - Input size: {self.opt.input_channel}x{self.opt.imgH}x{self.opt.imgW}")
        print(f"  - Output classes: {self.opt.num_class}")
        print(f"  - Opset version: {opset_version}")

        # 创建示例输入
        batch_size = 1
        dummy_input = torch.randn(batch_size, self.opt.input_channel,
                                  self.opt.imgH, self.opt.imgW,
                                  device=self.device)

        print(f"[3/4] 导出ONNX模型...")

        # 导出ONNX
        with torch.no_grad():
            torch.onnx.export(
                model.module,  # 使用unwrapped模型
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                },
                verbose=False
            )

        print(f"[4/4] 验证ONNX模型")

        # 验证导出的模型
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        # 获取模型大小
        model_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"\n✅ 导出成功!")
        print(f"  - 模型路径: {output_path}")
        print(f"  - 模型大小: {model_size:.2f} MB")
        print(f"  - 输入shape: [batch, {self.opt.input_channel}, {self.opt.imgH}, {self.opt.imgW}]")
        print(f"  - 输出shape: [batch, sequence_length, {self.opt.num_class}]")

        return output_path

    def test_onnx_inference(self, onnx_path, test_image_path=None):
        """
        测试ONNX模型推理

        Args:
            onnx_path: ONNX模型路径
            test_image_path: 测试图像路径（可选）
        """
        import onnxruntime as ort
        import numpy as np
        from PIL import Image

        print(f"\n[测试] 运行ONNX推理")

        # 创建ONNX Runtime会话
        sess = ort.InferenceSession(onnx_path)

        # 获取输入输出信息
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name

        print(f"  - 输入节点: {input_name}")
        print(f"  - 输出节点: {output_name}")

        # 准备测试输入
        if test_image_path and os.path.exists(test_image_path):
            # 从真实图像加载
            img = Image.open(test_image_path).convert('RGB')
            img = img.resize((self.opt.imgW, self.opt.imgH))
            img_array = np.array(img).transpose(2, 0, 1).astype(np.float32) / 255.0
        else:
            # 使用随机输入
            img_array = np.random.randn(self.opt.input_channel,
                                       self.opt.imgH,
                                       self.opt.imgW).astype(np.float32)

        # 添加batch维度
        input_data = np.expand_dims(img_array, axis=0)

        # 运行推理
        outputs = sess.run([output_name], {input_name: input_data})

        print(f"  - 推理成功!")
        print(f"  - 输出shape: {outputs[0].shape}")
        print(f"  - 输出范围: [{outputs[0].min():.3f}, {outputs[0].max():.3f}]")

        return outputs[0]


def create_unity_integration_guide(output_dir):
    """创建Unity集成指南"""

    guide = """
# Unity集成指南 - 号码牌识别

## 1. 准备工作

### 安装Unity Barracuda
1. 打开Unity Package Manager (Window > Package Manager)
2. 搜索并安装 "Barracuda" (推荐版本: 2.0+)

### 导入ONNX模型
1. 将 `bib_recognition.onnx` 拖入Unity项目的 `Assets/Models/` 目录
2. Unity会自动转换为 `.nn` 格式
3. 在Inspector中检查模型导入设置

## 2. C#推理代码

```csharp
using Unity.Barracuda;
using UnityEngine;

public class BibRecognition : MonoBehaviour
{
    // 模型和资源
    public NNModel modelAsset;
    private Model runtimeModel;
    private IWorker worker;

    // 配置参数
    private const int IMG_WIDTH = 64;
    private const int IMG_HEIGHT = 32;
    private const int IMG_CHANNELS = 3;

    // 字符映射 (与训练时一致)
    private string characters = "0123456789";

    // 多帧投票缓冲
    private System.Collections.Generic.Queue<string> predictions =
        new System.Collections.Generic.Queue<string>();
    private const int VOTING_WINDOW = 5;

    void Start()
    {
        // 加载模型
        runtimeModel = ModelLoader.Load(modelAsset);

        // 创建Worker (GPU推荐使用ComputePrecompiled)
        worker = WorkerFactory.CreateWorker(WorkerFactory.Type.ComputePrecompiled, runtimeModel);

        Debug.Log("Bib Recognition Model Loaded Successfully");
    }

    /// <summary>
    /// 识别号码牌
    /// </summary>
    /// <param name="texture">输入图像 (Texture2D)</param>
    /// <returns>识别的号码 (01-99)</returns>
    public string RecognizeBib(Texture2D texture)
    {
        // 1. 预处理图像
        Tensor inputTensor = PreprocessImage(texture);

        // 2. 运行推理
        worker.Execute(inputTensor);

        // 3. 获取输出
        Tensor output = worker.PeekOutput();

        // 4. 后处理 (CTC解码)
        string prediction = DecodeOutput(output);

        // 5. 约束解码 (01-99)
        string constrainedPred = ConstrainedDecode(prediction);

        // 6. 多帧投票
        string finalResult = MultiFrameVoting(constrainedPred);

        // 清理
        inputTensor.Dispose();

        return finalResult;
    }

    /// <summary>
    /// 图像预处理
    /// </summary>
    Tensor PreprocessImage(Texture2D texture)
    {
        // 调整大小
        Texture2D resized = ResizeTexture(texture, IMG_WIDTH, IMG_HEIGHT);

        // 转换为Tensor (CHW格式, 归一化到0-1)
        float[] data = new float[IMG_CHANNELS * IMG_HEIGHT * IMG_WIDTH];

        Color[] pixels = resized.GetPixels();

        for (int c = 0; c < IMG_CHANNELS; c++)
        {
            for (int h = 0; h < IMG_HEIGHT; h++)
            {
                for (int w = 0; w < IMG_WIDTH; w++)
                {
                    int pixelIndex = h * IMG_WIDTH + w;
                    int dataIndex = c * IMG_HEIGHT * IMG_WIDTH + h * IMG_WIDTH + w;

                    if (c == 0) data[dataIndex] = pixels[pixelIndex].r;
                    else if (c == 1) data[dataIndex] = pixels[pixelIndex].g;
                    else data[dataIndex] = pixels[pixelIndex].b;
                }
            }
        }

        return new Tensor(1, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS, data);
    }

    /// <summary>
    /// CTC解码输出
    /// </summary>
    string DecodeOutput(Tensor output)
    {
        // output shape: [batch=1, sequence_length, num_classes=11]
        // 11个类别: [blank] + 0-9

        int seqLen = output.shape[1];
        int numClasses = output.shape[2];

        string decoded = "";
        int lastClass = -1;

        for (int t = 0; t < seqLen; t++)
        {
            // 获取最大概率的类别
            int maxClass = 0;
            float maxProb = output[0, t, 0];

            for (int c = 1; c < numClasses; c++)
            {
                if (output[0, t, c] > maxProb)
                {
                    maxProb = output[0, t, c];
                    maxClass = c;
                }
            }

            // CTC解码: 跳过blank(0)和重复字符
            if (maxClass != 0 && maxClass != lastClass)
            {
                decoded += characters[maxClass - 1];  // -1因为索引0是blank
            }

            lastClass = maxClass;
        }

        return decoded;
    }

    /// <summary>
    /// 约束解码 (确保01-99)
    /// </summary>
    string ConstrainedDecode(string prediction)
    {
        // 提取数字
        string digits = "";
        foreach (char c in prediction)
        {
            if (char.IsDigit(c))
                digits += c;
        }

        if (digits.Length == 0)
            return null;

        // 取前两位
        if (digits.Length >= 2)
            digits = digits.Substring(0, 2);

        int number = int.Parse(digits);

        // 范围检查
        if (number < 1 || number > 99)
            return null;

        // 格式化为两位数
        return number.ToString("D2");
    }

    /// <summary>
    /// 多帧投票
    /// </summary>
    string MultiFrameVoting(string prediction)
    {
        if (prediction == null)
            return null;

        // 添加到缓冲
        predictions.Enqueue(prediction);

        if (predictions.Count > VOTING_WINDOW)
            predictions.Dequeue();

        // 统计投票
        System.Collections.Generic.Dictionary<string, int> votes =
            new System.Collections.Generic.Dictionary<string, int>();

        foreach (string pred in predictions)
        {
            if (votes.ContainsKey(pred))
                votes[pred]++;
            else
                votes[pred] = 1;
        }

        // 返回票数最多的
        string bestPred = null;
        int maxVotes = 0;

        foreach (var kvp in votes)
        {
            if (kvp.Value > maxVotes)
            {
                maxVotes = kvp.Value;
                bestPred = kvp.Key;
            }
        }

        return (maxVotes >= 3) ? bestPred : null;
    }

    /// <summary>
    /// 调整图像大小
    /// </summary>
    Texture2D ResizeTexture(Texture2D source, int targetWidth, int targetHeight)
    {
        RenderTexture rt = RenderTexture.GetTemporary(targetWidth, targetHeight);
        RenderTexture.active = rt;

        Graphics.Blit(source, rt);

        Texture2D result = new Texture2D(targetWidth, targetHeight, TextureFormat.RGB24, false);
        result.ReadPixels(new Rect(0, 0, targetWidth, targetHeight), 0, 0);
        result.Apply();

        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);

        return result;
    }

    void OnDestroy()
    {
        worker?.Dispose();
    }
}
```

## 3. 使用示例

```csharp
public class BibDetector : MonoBehaviour
{
    public BibRecognition recognizer;
    public Camera mainCamera;

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Space))
        {
            // 截取相机画面
            Texture2D screenshot = CaptureCamera();

            // 识别号码牌
            string bibNumber = recognizer.RecognizeBib(screenshot);

            if (bibNumber != null)
            {
                Debug.Log($"Detected Bib Number: {bibNumber}");
            }
            else
            {
                Debug.Log("No valid bib number detected");
            }
        }
    }

    Texture2D CaptureCamera()
    {
        RenderTexture rt = new RenderTexture(Screen.width, Screen.height, 24);
        mainCamera.targetTexture = rt;
        mainCamera.Render();

        RenderTexture.active = rt;
        Texture2D screenshot = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
        screenshot.ReadPixels(new Rect(0, 0, Screen.width, Screen.height), 0, 0);
        screenshot.Apply();

        mainCamera.targetTexture = null;
        RenderTexture.active = null;
        Destroy(rt);

        return screenshot;
    }
}
```

## 4. 性能优化建议

### GPU加速
```csharp
// 使用GPU Worker (最快)
worker = WorkerFactory.CreateWorker(WorkerFactory.Type.ComputePrecompiled, runtimeModel);

// 或使用CPU Worker (备选)
worker = WorkerFactory.CreateWorker(WorkerFactory.Type.CSharpBurst, runtimeModel);
```

### 批处理
```csharp
// 如果同时处理多个号码牌,使用批处理
Tensor batchInput = new Tensor(batchSize, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS);
// ... 填充数据
worker.Execute(batchInput);
```

### 异步推理
```csharp
using Unity.Jobs;

// 在后台线程运行推理,避免阻塞主线程
IEnumerator RecognizeAsync(Texture2D texture, System.Action<string> callback)
{
    Tensor inputTensor = PreprocessImage(texture);

    worker.Execute(inputTensor);

    // 等待一帧,让GPU完成计算
    yield return null;

    Tensor output = worker.PeekOutput();
    string result = DecodeOutput(output);

    inputTensor.Dispose();

    callback(result);
}
```

## 5. 故障排除

### 模型导入失败
- 确保ONNX opset版本为11或12
- 检查模型是否包含不支持的算子
- 尝试简化模型结构

### 推理结果不准确
- 检查图像预处理是否正确 (大小、归一化)
- 验证字符映射顺序与训练时一致
- 调整多帧投票参数

### 性能问题
- 使用ComputePrecompiled worker
- 降低输入图像分辨率
- 减少推理频率 (如每3帧识别一次)

## 6. 测试清单

- [ ] 模型成功导入Unity
- [ ] 基本推理功能正常
- [ ] 约束解码工作正常 (01-99)
- [ ] 多帧投票降低误识别
- [ ] 帧率满足要求 (>30 FPS)
- [ ] 在不同光照条件下测试
- [ ] 在不同角度下测试
- [ ] 运动模糊场景测试
"""

    output_path = os.path.join(output_dir, 'UNITY_INTEGRATION_GUIDE.md')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(guide)

    print(f"\n📖 Unity集成指南已创建: {output_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='导出PyTorch模型为ONNX (用于Unity)')
    parser.add_argument('--model_path', required=True, help='PyTorch模型权重路径')
    parser.add_argument('--output_path', default='bib_recognition.onnx', help='ONNX输出路径')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset版本')

    # 模型配置 (必须与训练时一致)
    parser.add_argument('--imgH', type=int, default=32, help='图像高度')
    parser.add_argument('--imgW', type=int, default=64, help='图像宽度')
    parser.add_argument('--input_channel', type=int, default=3, help='输入通道数')
    parser.add_argument('--output_channel', type=int, default=256, help='特征输出通道数')
    parser.add_argument('--character', type=str, default='0123456789', help='字符集')
    parser.add_argument('--batch_max_length', type=int, default=2, help='最大序列长度')

    # 模型结构 (必须与训练时一致)
    parser.add_argument('--Transformation', default='None', help='Transformation stage')
    parser.add_argument('--FeatureExtraction', default='VGG', help='FeatureExtraction stage')
    parser.add_argument('--SequenceModeling', default='None', help='SequenceModeling stage')
    parser.add_argument('--Prediction', default='CTC', help='Prediction stage')
    parser.add_argument('--num_fiducial', type=int, default=20, help='number of fiducial points')
    parser.add_argument('--hidden_size', type=int, default=256, help='LSTM hidden size')

    # 测试选项
    parser.add_argument('--test_image', type=str, default=None, help='测试图像路径')
    parser.add_argument('--create_guide', action='store_true', help='创建Unity集成指南')

    args = parser.parse_args()

    # 添加num_class
    args.num_class = len(args.character) + 1  # +1 for [blank] token in CTC
    args.rgb = (args.input_channel == 3)

    print("=" * 60)
    print("ONNX模型导出工具 - Unity集成")
    print("=" * 60)

    # 创建导出器
    exporter = ONNXExporter(args)

    # 导出模型
    onnx_path = exporter.export(args.model_path, args.output_path, args.opset)

    # 测试推理
    try:
        exporter.test_onnx_inference(onnx_path, args.test_image)
    except ImportError:
        print("\n⚠️  onnxruntime未安装,跳过推理测试")
        print("   安装: pip install onnxruntime")

    # 创建Unity集成指南
    if args.create_guide:
        guide_dir = os.path.dirname(args.output_path) or '.'
        create_unity_integration_guide(guide_dir)

    print("\n" + "=" * 60)
    print("下一步:")
    print("  1. 安装onnxruntime测试模型: pip install onnxruntime")
    print("  2. 将ONNX模型导入Unity项目")
    print("  3. 参考UNITY_INTEGRATION_GUIDE.md完成集成")
    print("=" * 60)


if __name__ == '__main__':
    main()
