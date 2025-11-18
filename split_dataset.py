"""
数据集划分脚本 - 将数据分为训练集和验证集
"""

import os
import shutil
import random
import argparse
from pathlib import Path


def split_dataset(data_dir, train_ratio=0.9, output_dir='split_data', seed=42):
    """
    划分数据集为训练集和验证集

    Args:
        data_dir: 数据目录
        train_ratio: 训练集比例
        output_dir: 输出目录
        seed: 随机种子
    """
    random.seed(seed)

    # 创建输出目录
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 读取标签文件
    labels_file = os.path.join(data_dir, 'labels.txt')
    if not os.path.exists(labels_file):
        print(f"错误: 标签文件不存在: {labels_file}")
        return

    with open(labels_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 打乱数据
    random.shuffle(lines)

    # 划分
    split_idx = int(len(lines) * train_ratio)
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]

    print(f"总样本数: {len(lines)}")
    print(f"训练集: {len(train_lines)} ({train_ratio*100:.1f}%)")
    print(f"验证集: {len(val_lines)} ({(1-train_ratio)*100:.1f}%)")

    # 复制文件
    def copy_files(lines, target_dir):
        labels = []
        for line in lines:
            parts = line.strip().split('\t')
            if len(parts) != 2:
                continue

            filename, label = parts
            src_path = os.path.join(data_dir, filename)

            if os.path.exists(src_path):
                shutil.copy(src_path, os.path.join(target_dir, filename))
                labels.append(line.strip())

        # 保存标签
        with open(os.path.join(target_dir, 'labels.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(labels))

    print("\n复制训练集...")
    copy_files(train_lines, train_dir)

    print("复制验证集...")
    copy_files(val_lines, val_dir)

    print(f"\n✅ 完成! 数据已保存到: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='划分数据集')
    parser.add_argument('--data_dir', required=True, help='数据目录')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='训练集比例')
    parser.add_argument('--output_dir', default='split_data', help='输出目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    args = parser.parse_args()

    split_dataset(args.data_dir, args.train_ratio, args.output_dir, args.seed)
