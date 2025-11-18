"""
号码牌数据增强脚本 - 针对运动场景优化
包括: 运动模糊、角度变化、光照变化、透视变换、噪声、遮挡等
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import random
import os
from pathlib import Path
import argparse


class BibAugmentation:
    """运动号码牌专用数据增强"""

    def __init__(self):
        self.aug_methods = {
            'motion_blur': self.add_motion_blur,
            'rotation': self.add_rotation,
            'brightness': self.adjust_brightness,
            'contrast': self.adjust_contrast,
            'perspective': self.add_perspective,
            'gaussian_noise': self.add_gaussian_noise,
            'shadow': self.add_shadow,
            'occlusion': self.add_occlusion,
            'scale': self.add_scale,
            'gaussian_blur': self.add_gaussian_blur,
        }

    def add_motion_blur(self, img, intensity=None):
        """运动模糊（模拟运动员奔跑）"""
        if intensity is None:
            intensity = random.randint(5, 15)

        img_cv = np.array(img)

        # 生成运动模糊核
        kernel_size = intensity
        kernel_motion_blur = np.zeros((kernel_size, kernel_size))

        # 随机方向的运动模糊
        angle = random.choice([0, 45, 90, 135, 180])
        if angle == 0:  # 水平
            kernel_motion_blur[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        elif angle == 90:  # 垂直
            kernel_motion_blur[:, int((kernel_size-1)/2)] = np.ones(kernel_size)
        else:  # 对角线
            for i in range(kernel_size):
                kernel_motion_blur[i, i] = 1

        kernel_motion_blur = kernel_motion_blur / kernel_size

        # 应用模糊
        output = cv2.filter2D(img_cv, -1, kernel_motion_blur)
        return Image.fromarray(output)

    def add_rotation(self, img, angle=None):
        """旋转（模拟相机角度变化）"""
        if angle is None:
            angle = random.uniform(-15, 15)

        return img.rotate(angle, fillcolor='white', expand=False)

    def adjust_brightness(self, img, factor=None):
        """亮度调整（模拟不同光照条件）"""
        if factor is None:
            factor = random.uniform(0.6, 1.4)

        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)

    def adjust_contrast(self, img, factor=None):
        """对比度调整"""
        if factor is None:
            factor = random.uniform(0.7, 1.3)

        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)

    def add_perspective(self, img, intensity=None):
        """透视变换（模拟观看角度）"""
        if intensity is None:
            intensity = random.uniform(0.05, 0.15)

        img_cv = np.array(img)
        h, w = img_cv.shape[:2]

        # 定义源点和目标点
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])

        # 随机扰动
        offset = int(w * intensity)
        pts2 = np.float32([
            [random.randint(0, offset), random.randint(0, offset)],
            [w - random.randint(0, offset), random.randint(0, offset)],
            [random.randint(0, offset), h - random.randint(0, offset)],
            [w - random.randint(0, offset), h - random.randint(0, offset)]
        ])

        # 透视变换矩阵
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        result = cv2.warpPerspective(img_cv, matrix, (w, h),
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))

        return Image.fromarray(result)

    def add_gaussian_noise(self, img, mean=0, std=None):
        """高斯噪声"""
        if std is None:
            std = random.uniform(5, 20)

        img_cv = np.array(img).astype(np.float32)
        noise = np.random.normal(mean, std, img_cv.shape)
        noisy_img = np.clip(img_cv + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(noisy_img)

    def add_shadow(self, img):
        """添加阴影效果"""
        img_cv = np.array(img)
        h, w = img_cv.shape[:2]

        # 创建随机阴影mask
        mask = np.ones((h, w), dtype=np.float32)

        # 随机阴影位置
        x1, y1 = random.randint(0, w//2), random.randint(0, h//2)
        x2, y2 = random.randint(w//2, w), random.randint(h//2, h)

        cv2.rectangle(mask, (x1, y1), (x2, y2), 0.5, -1)
        mask = cv2.GaussianBlur(mask, (51, 51), 30)

        # 应用阴影
        if len(img_cv.shape) == 3:
            mask = np.stack([mask] * 3, axis=2)

        shadowed = (img_cv * mask).astype(np.uint8)
        return Image.fromarray(shadowed)

    def add_occlusion(self, img):
        """添加遮挡（模拟手臂、其他选手遮挡）"""
        img_cv = np.array(img)
        h, w = img_cv.shape[:2]

        # 随机遮挡位置和大小
        occlude_h = random.randint(h//4, h//2)
        occlude_w = random.randint(w//6, w//3)

        x = random.randint(0, max(1, w - occlude_w))
        y = random.randint(0, max(1, h - occlude_h))

        # 随机遮挡颜色（模拟皮肤、衣服）
        color = random.choice([
            (200, 180, 160),  # 皮肤色
            (50, 50, 50),     # 深色衣服
            (200, 200, 200),  # 浅色衣服
        ])

        cv2.rectangle(img_cv, (x, y), (x + occlude_w, y + occlude_h), color, -1)

        return Image.fromarray(img_cv)

    def add_scale(self, img, scale_factor=None):
        """缩放变换"""
        if scale_factor is None:
            scale_factor = random.uniform(0.8, 1.2)

        w, h = img.size
        new_w, new_h = int(w * scale_factor), int(h * scale_factor)

        resized = img.resize((new_w, new_h), Image.LANCZOS)

        # 裁剪或填充回原始尺寸
        if scale_factor > 1:
            # 裁剪
            left = (new_w - w) // 2
            top = (new_h - h) // 2
            resized = resized.crop((left, top, left + w, top + h))
        else:
            # 填充
            new_img = Image.new('RGB', (w, h), (255, 255, 255))
            offset = ((w - new_w) // 2, (h - new_h) // 2)
            new_img.paste(resized, offset)
            resized = new_img

        return resized

    def add_gaussian_blur(self, img, radius=None):
        """高斯模糊"""
        if radius is None:
            radius = random.uniform(0.5, 2.0)

        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    def augment(self, img, num_augmentations=3, specific_augs=None):
        """
        应用多个增强

        Args:
            img: PIL Image
            num_augmentations: 应用增强的数量
            specific_augs: 指定特定的增强方法列表

        Returns:
            augmented PIL Image
        """
        if specific_augs is None:
            # 随机选择增强方法
            aug_names = random.sample(list(self.aug_methods.keys()),
                                     min(num_augmentations, len(self.aug_methods)))
        else:
            aug_names = specific_augs

        augmented_img = img.copy()

        for aug_name in aug_names:
            if aug_name in self.aug_methods:
                augmented_img = self.aug_methods[aug_name](augmented_img)

        return augmented_img


def generate_bib_number_image(number, font_path=None, img_size=(64, 32)):
    """
    生成号码牌图像（用于数据生成）

    Args:
        number: 号码（1-99）
        font_path: 字体文件路径
        img_size: 图像尺寸 (width, height)

    Returns:
        PIL Image
    """
    from PIL import ImageDraw, ImageFont

    img = Image.new('RGB', img_size, color='white')
    draw = ImageDraw.Draw(img)

    # 格式化号码为两位数
    text = f"{number:02d}"

    # 使用默认字体或指定字体
    try:
        if font_path and os.path.exists(font_path):
            font = ImageFont.truetype(font_path, size=24)
        else:
            font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()

    # 获取文本尺寸并居中
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    position = ((img_size[0] - text_width) // 2, (img_size[1] - text_height) // 2)

    # 绘制文本
    draw.text(position, text, fill='black', font=font)

    return img


def batch_augment_dataset(input_dir, output_dir, num_aug_per_image=5):
    """
    批量增强数据集

    Args:
        input_dir: 输入图像目录
        output_dir: 输出目录
        num_aug_per_image: 每张图像生成的增强版本数
    """
    os.makedirs(output_dir, exist_ok=True)

    augmenter = BibAugmentation()
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    image_files = list(input_path.glob('*.png')) + list(input_path.glob('*.jpg'))

    print(f"Found {len(image_files)} images in {input_dir}")

    for img_file in image_files:
        try:
            img = Image.open(img_file).convert('RGB')
            base_name = img_file.stem
            ext = img_file.suffix

            # 保存原始图像
            img.save(output_path / f"{base_name}_original{ext}")

            # 生成增强版本
            for i in range(num_aug_per_image):
                aug_img = augmenter.augment(img, num_augmentations=random.randint(2, 4))
                aug_img.save(output_path / f"{base_name}_aug_{i}{ext}")

            print(f"Processed: {img_file.name} -> {num_aug_per_image} augmented versions")

        except Exception as e:
            print(f"Error processing {img_file.name}: {e}")


def generate_synthetic_dataset(output_dir, num_samples=1000, font_path=None):
    """
    生成合成号码牌数据集（01-99）

    Args:
        output_dir: 输出目录
        num_samples: 生成样本数
        font_path: 字体文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    augmenter = BibAugmentation()

    labels = []

    for i in range(num_samples):
        # 随机选择号码 (01-99)
        number = random.randint(1, 99)

        # 生成基础图像
        img = generate_bib_number_image(number, font_path)

        # 应用增强
        if random.random() > 0.2:  # 80%的图像应用增强
            img = augmenter.augment(img, num_augmentations=random.randint(1, 3))

        # 保存图像
        filename = f"bib_{i:06d}_{number:02d}.png"
        img.save(os.path.join(output_dir, filename))

        # 记录标签
        labels.append(f"{filename}\t{number:02d}")

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_samples} samples")

    # 保存标签文件
    with open(os.path.join(output_dir, 'labels.txt'), 'w') as f:
        f.write('\n'.join(labels))

    print(f"Generated {num_samples} synthetic bib number images in {output_dir}")
    print(f"Labels saved to {output_dir}/labels.txt")


def demo_augmentation(image_path, output_dir):
    """演示所有增强效果"""
    os.makedirs(output_dir, exist_ok=True)

    img = Image.open(image_path).convert('RGB')
    augmenter = BibAugmentation()

    # 保存原始图像
    img.save(os.path.join(output_dir, '00_original.png'))

    # 应用每种增强
    for i, (name, method) in enumerate(augmenter.aug_methods.items(), 1):
        aug_img = method(img)
        aug_img.save(os.path.join(output_dir, f'{i:02d}_{name}.png'))
        print(f"Saved: {name}")

    print(f"\nAll augmentation demos saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='号码牌数据增强工具')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['augment', 'generate', 'demo'],
                       help='运行模式: augment(增强现有图像), generate(生成合成数据), demo(演示效果)')
    parser.add_argument('--input_dir', type=str, help='输入图像目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--num_aug', type=int, default=5, help='每张图像的增强数量')
    parser.add_argument('--num_samples', type=int, default=1000, help='生成样本数（generate模式）')
    parser.add_argument('--font_path', type=str, default=None, help='字体文件路径')
    parser.add_argument('--demo_image', type=str, help='演示图像路径（demo模式）')

    args = parser.parse_args()

    if args.mode == 'augment':
        if not args.input_dir:
            print("Error: --input_dir is required for augment mode")
            exit(1)
        batch_augment_dataset(args.input_dir, args.output_dir, args.num_aug)

    elif args.mode == 'generate':
        generate_synthetic_dataset(args.output_dir, args.num_samples, args.font_path)

    elif args.mode == 'demo':
        if not args.demo_image:
            print("Error: --demo_image is required for demo mode")
            exit(1)
        demo_augmentation(args.demo_image, args.output_dir)

    print("\n✅ Done!")
