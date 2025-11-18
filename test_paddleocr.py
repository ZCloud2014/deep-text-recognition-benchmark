"""
PaddleOCR测试脚本 - 对比评估
用于评估PaddleOCR在号码牌识别任务上的性能
"""

import os
import time
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import json


class PaddleOCRBibTester:
    """PaddleOCR号码牌测试器"""

    def __init__(self, use_gpu=True, lang='en', det=True, rec=True, cls=True):
        """
        Args:
            use_gpu: 是否使用GPU
            lang: 语言 ('en' for English/digits)
            det: 是否启用文本检测
            rec: 是否启用文本识别
            cls: 是否启用文本方向分类
        """
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError(
                "PaddleOCR未安装!\n"
                "安装CPU版本: pip install paddleocr\n"
                "安装GPU版本: pip install paddlepaddle-gpu paddleocr"
            )

        print("初始化PaddleOCR...")
        self.ocr = PaddleOCR(
            use_angle_cls=cls,
            lang=lang,
            use_gpu=use_gpu,
            det=det,
            rec=rec,
            show_log=False
        )
        print("✅ PaddleOCR初始化完成")

    def recognize_single(self, image_path):
        """
        识别单张图像

        Args:
            image_path: 图像路径

        Returns:
            dict: {
                'text': 识别文本,
                'confidence': 置信度,
                'time': 推理时间(ms),
                'boxes': 检测框坐标 (如果启用检测)
            }
        """
        start_time = time.time()

        result = self.ocr.ocr(str(image_path), cls=True)

        inference_time = (time.time() - start_time) * 1000  # ms

        # 解析结果
        if result and len(result) > 0 and result[0]:
            # 取第一个检测结果
            first_result = result[0][0]
            box = first_result[0]  # 检测框坐标
            text_info = first_result[1]
            text = text_info[0]
            confidence = text_info[1]

            return {
                'text': text,
                'confidence': confidence,
                'time': inference_time,
                'boxes': box,
                'raw_result': result
            }
        else:
            return {
                'text': '',
                'confidence': 0.0,
                'time': inference_time,
                'boxes': None,
                'raw_result': result
            }

    def batch_test(self, image_dir, gt_file=None):
        """
        批量测试

        Args:
            image_dir: 图像目录
            gt_file: ground truth文件 (格式: filename\tlabel)

        Returns:
            dict: 测试统计结果
        """
        image_path = Path(image_dir)
        image_files = list(image_path.glob('*.png')) + \
                     list(image_path.glob('*.jpg')) + \
                     list(image_path.glob('*.jpeg'))

        print(f"\n开始批量测试: {len(image_files)} 张图像")

        # 加载ground truth
        gt_dict = {}
        if gt_file and os.path.exists(gt_file):
            with open(gt_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        filename, label = parts
                        gt_dict[filename] = label

        results = []
        correct_count = 0
        total_time = 0

        for i, img_file in enumerate(image_files):
            result = self.recognize_single(img_file)

            filename = img_file.name
            pred_text = result['text']

            # 约束解码 (01-99)
            decoded_text = self._constrained_decode(pred_text)

            # 比对ground truth
            gt_text = gt_dict.get(filename, None)
            is_correct = (decoded_text == gt_text) if gt_text else None

            if is_correct:
                correct_count += 1

            total_time += result['time']

            results.append({
                'filename': filename,
                'pred_raw': pred_text,
                'pred_decoded': decoded_text,
                'gt': gt_text,
                'correct': is_correct,
                'confidence': result['confidence'],
                'time': result['time']
            })

            if (i + 1) % 100 == 0:
                print(f"  处理进度: {i+1}/{len(image_files)}")

        # 统计
        stats = {
            'total_images': len(image_files),
            'avg_time': total_time / len(image_files) if image_files else 0,
            'total_time': total_time,
            'fps': 1000.0 / (total_time / len(image_files)) if total_time > 0 else 0
        }

        if gt_dict:
            stats['accuracy'] = correct_count / len(image_files) if image_files else 0
            stats['correct_count'] = correct_count

        print(f"\n✅ 测试完成!")
        print(f"  - 总图像数: {stats['total_images']}")
        print(f"  - 平均耗时: {stats['avg_time']:.2f} ms")
        print(f"  - 平均FPS: {stats['fps']:.2f}")
        if 'accuracy' in stats:
            print(f"  - 准确率: {stats['accuracy']*100:.2f}%")

        return results, stats

    def _constrained_decode(self, text):
        """约束解码 (01-99)"""
        if not text:
            return None

        # 提取数字
        digits = ''.join([c for c in text if c.isdigit()])

        if len(digits) == 0:
            return None
        elif len(digits) >= 2:
            digits = digits[:2]

        try:
            num = int(digits)
            if 1 <= num <= 99:
                return f"{num:02d}"
        except:
            pass

        return None

    def visualize_result(self, image_path, output_path=None):
        """
        可视化识别结果

        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径 (可选)
        """
        from PIL import ImageDraw, ImageFont

        result = self.recognize_single(image_path)

        img = Image.open(image_path).convert('RGB')
        draw = ImageDraw.Draw(img)

        # 绘制检测框
        if result['boxes']:
            box = result['boxes']
            # box是4个点的坐标
            points = [(int(p[0]), int(p[1])) for p in box]
            draw.polygon(points, outline='red', width=2)

        # 添加识别文本
        text = f"{result['text']} ({result['confidence']:.2f})"
        draw.text((10, 10), text, fill='green')

        if output_path:
            img.save(output_path)
            print(f"可视化结果已保存: {output_path}")
        else:
            img.show()

        return img


def compare_with_current_model(paddle_results, current_results_file):
    """
    对比PaddleOCR和当前模型的性能

    Args:
        paddle_results: PaddleOCR测试结果
        current_results_file: 当前模型结果文件 (JSON格式)

    Returns:
        对比统计
    """
    if not os.path.exists(current_results_file):
        print(f"⚠️  当前模型结果文件不存在: {current_results_file}")
        return None

    with open(current_results_file, 'r') as f:
        current_results = json.load(f)

    print("\n" + "=" * 60)
    print("性能对比: PaddleOCR vs 当前模型")
    print("=" * 60)

    comparison = {
        'paddleocr': paddle_results,
        'current_model': current_results
    }

    # 准确率对比
    if 'accuracy' in paddle_results and 'accuracy' in current_results:
        print(f"\n📊 准确率:")
        print(f"  PaddleOCR:     {paddle_results['accuracy']*100:.2f}%")
        print(f"  当前模型:      {current_results['accuracy']*100:.2f}%")
        diff = (paddle_results['accuracy'] - current_results['accuracy']) * 100
        print(f"  差异:          {diff:+.2f}%")

    # 速度对比
    print(f"\n⚡ 推理速度:")
    print(f"  PaddleOCR:     {paddle_results['avg_time']:.2f} ms ({paddle_results['fps']:.2f} FPS)")
    print(f"  当前模型:      {current_results.get('avg_time', 'N/A')} ms")

    # 模型大小对比
    if 'model_size' in current_results:
        print(f"\n📦 模型大小:")
        print(f"  PaddleOCR:     ~16 MB (检测+识别)")
        print(f"  当前模型:      {current_results['model_size']:.2f} MB")

    return comparison


def demo_single_image(image_path, visualize=True):
    """演示单张图像识别"""
    print("=" * 60)
    print("PaddleOCR 单图像识别演示")
    print("=" * 60)

    tester = PaddleOCRBibTester(use_gpu=True)

    result = tester.recognize_single(image_path)

    print(f"\n图像: {image_path}")
    print(f"识别结果: {result['text']}")
    print(f"置信度: {result['confidence']:.3f}")
    print(f"推理时间: {result['time']:.2f} ms")

    # 约束解码
    decoded = tester._constrained_decode(result['text'])
    print(f"解码后号码: {decoded}")

    if visualize:
        output_path = image_path.replace('.', '_paddleocr.')
        tester.visualize_result(image_path, output_path)

    return result


def main():
    parser = argparse.ArgumentParser(description='PaddleOCR号码牌识别测试')
    parser.add_argument('--mode', type=str, default='demo',
                       choices=['demo', 'batch', 'compare'],
                       help='测试模式')
    parser.add_argument('--image', type=str, help='单张图像路径 (demo模式)')
    parser.add_argument('--image_dir', type=str, help='图像目录 (batch模式)')
    parser.add_argument('--gt_file', type=str, help='Ground truth文件')
    parser.add_argument('--output', type=str, default='paddleocr_results.json',
                       help='输出结果文件')
    parser.add_argument('--current_results', type=str,
                       help='当前模型结果文件 (compare模式)')
    parser.add_argument('--use_gpu', action='store_true', default=True,
                       help='使用GPU')
    parser.add_argument('--visualize', action='store_true', help='可视化结果')

    args = parser.parse_args()

    if args.mode == 'demo':
        if not args.image:
            print("错误: demo模式需要--image参数")
            return

        demo_single_image(args.image, args.visualize)

    elif args.mode == 'batch':
        if not args.image_dir:
            print("错误: batch模式需要--image_dir参数")
            return

        tester = PaddleOCRBibTester(use_gpu=args.use_gpu)
        results, stats = tester.batch_test(args.image_dir, args.gt_file)

        # 保存结果
        output_data = {
            'stats': stats,
            'results': results
        }

        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存: {args.output}")

    elif args.mode == 'compare':
        if not args.image_dir or not args.current_results:
            print("错误: compare模式需要--image_dir和--current_results参数")
            return

        # 运行PaddleOCR测试
        tester = PaddleOCRBibTester(use_gpu=args.use_gpu)
        results, stats = tester.batch_test(args.image_dir, args.gt_file)

        # 对比
        comparison = compare_with_current_model(stats, args.current_results)

        # 保存对比结果
        if comparison:
            compare_output = args.output.replace('.json', '_comparison.json')
            with open(compare_output, 'w', encoding='utf-8') as f:
                json.dump(comparison, f, indent=2)
            print(f"\n对比结果已保存: {compare_output}")


if __name__ == '__main__':
    # 如果直接运行,显示帮助信息
    import sys

    if len(sys.argv) == 1:
        print("=" * 60)
        print("PaddleOCR 号码牌识别测试工具")
        print("=" * 60)
        print("\n使用方法:")
        print("\n1. 单图像测试:")
        print("   python test_paddleocr.py --mode demo --image path/to/image.png --visualize")
        print("\n2. 批量测试:")
        print("   python test_paddleocr.py --mode batch --image_dir path/to/images --gt_file labels.txt")
        print("\n3. 性能对比:")
        print("   python test_paddleocr.py --mode compare --image_dir path/to/images \\")
        print("       --gt_file labels.txt --current_results current_model_results.json")
        print("\n安装依赖:")
        print("   pip install paddlepaddle-gpu paddleocr  # GPU版本")
        print("   pip install paddleocr  # CPU版本")
        print("=" * 60)
    else:
        main()
