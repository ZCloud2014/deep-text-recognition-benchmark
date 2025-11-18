"""
号码牌约束解码器 - 确保识别结果在01-99范围内
包含: 约束解码、多帧投票、置信度评估
"""

import re
from collections import Counter, defaultdict
from typing import List, Tuple, Optional
import numpy as np


class BibConstrainedDecoder:
    """号码牌约束解码器 (01-99)"""

    def __init__(self, min_number=1, max_number=99, min_confidence=0.8):
        """
        Args:
            min_number: 最小号码（默认1）
            max_number: 最大号码（默认99）
            min_confidence: 最小置信度阈值
        """
        self.min_number = min_number
        self.max_number = max_number
        self.min_confidence = min_confidence

    def decode(self, pred_text: str, confidence: float) -> Tuple[Optional[str], float]:
        """
        约束解码单个预测结果

        Args:
            pred_text: 原始预测文本
            confidence: 预测置信度

        Returns:
            (解码后号码, 调整后置信度) 或 (None, 0.0) 如果无效
        """
        # 步骤1: 提取数字
        digits = ''.join([c for c in pred_text if c.isdigit()])

        # 步骤2: 处理长度
        if len(digits) == 0:
            return None, 0.0
        elif len(digits) == 1:
            # 单个数字，尝试恢复
            num = int(digits)
            if num == 0:
                return None, 0.0  # "0" 不是有效号码
            # 降低置信度（因为可能缺失一位）
            confidence *= 0.7
        elif len(digits) == 2:
            num = int(digits)
        else:
            # 多于2位，取前两位（降低置信度）
            num = int(digits[:2])
            confidence *= 0.8

        # 步骤3: 范围约束
        if not (self.min_number <= num <= self.max_number):
            # 尝试修正
            if num > self.max_number:
                # 可能是识别错误，取模
                corrected = num % 100
                if self.min_number <= corrected <= self.max_number:
                    num = corrected
                    confidence *= 0.6  # 大幅降低置信度
                else:
                    return None, 0.0
            else:
                return None, 0.0

        # 步骤4: 格式化为两位数
        result = f"{num:02d}"

        # 步骤5: 置信度筛选
        if confidence < self.min_confidence:
            return result, confidence  # 返回但标记为低置信度

        return result, confidence

    def decode_with_alternatives(self, pred_text: str, confidence: float) -> List[Tuple[str, float]]:
        """
        生成多个可能的解码结果（用于多帧融合）

        Args:
            pred_text: 原始预测文本
            confidence: 预测置信度

        Returns:
            [(候选号码, 置信度), ...] 按置信度降序排列
        """
        alternatives = []

        # 主解码
        primary, primary_conf = self.decode(pred_text, confidence)
        if primary:
            alternatives.append((primary, primary_conf))

        # 生成替代解码
        digits = ''.join([c for c in pred_text if c.isdigit()])

        if len(digits) >= 2:
            # 尝试不同的数字组合
            for i in range(len(digits) - 1):
                candidate_digits = digits[i:i+2]
                try:
                    num = int(candidate_digits)
                    if self.min_number <= num <= self.max_number:
                        result = f"{num:02d}"
                        # 根据位置调整置信度
                        alt_conf = confidence * (0.9 ** i)
                        if result not in [alt[0] for alt in alternatives]:
                            alternatives.append((result, alt_conf))
                except:
                    continue

        # 按置信度降序排序
        alternatives.sort(key=lambda x: x[1], reverse=True)

        return alternatives


class MultiFrameVoting:
    """多帧投票器 - 融合多帧识别结果"""

    def __init__(self, window_size=5, voting_strategy='weighted',
                 min_votes=3, timeout_frames=10):
        """
        Args:
            window_size: 投票窗口大小（帧数）
            voting_strategy: 投票策略 ('majority', 'weighted', 'confidence')
            min_votes: 最小投票数
            timeout_frames: 超时帧数（无有效识别时清空缓冲）
        """
        self.window_size = window_size
        self.voting_strategy = voting_strategy
        self.min_votes = min_votes
        self.timeout_frames = timeout_frames

        self.predictions_buffer = []  # [(bib_number, confidence, timestamp), ...]
        self.frame_counter = 0
        self.last_valid_frame = 0

    def add_prediction(self, bib_number: Optional[str], confidence: float):
        """
        添加新的预测结果

        Args:
            bib_number: 识别的号码（可以是None）
            confidence: 置信度
        """
        self.frame_counter += 1

        if bib_number is not None:
            self.predictions_buffer.append((bib_number, confidence, self.frame_counter))
            self.last_valid_frame = self.frame_counter

            # 保持窗口大小
            if len(self.predictions_buffer) > self.window_size:
                self.predictions_buffer.pop(0)

        # 超时检查
        if self.frame_counter - self.last_valid_frame > self.timeout_frames:
            self.reset()

    def vote(self) -> Tuple[Optional[str], float]:
        """
        执行投票，返回最可能的号码

        Returns:
            (最可能的号码, 综合置信度) 或 (None, 0.0)
        """
        if len(self.predictions_buffer) < self.min_votes:
            return None, 0.0

        if self.voting_strategy == 'majority':
            return self._majority_vote()
        elif self.voting_strategy == 'weighted':
            return self._weighted_vote()
        elif self.voting_strategy == 'confidence':
            return self._confidence_vote()
        else:
            raise ValueError(f"Unknown voting strategy: {self.voting_strategy}")

    def _majority_vote(self) -> Tuple[Optional[str], float]:
        """简单多数投票"""
        votes = [pred[0] for pred in self.predictions_buffer]
        counter = Counter(votes)

        most_common = counter.most_common(1)[0]
        bib_number, count = most_common

        if count >= self.min_votes:
            # 计算该号码的平均置信度
            confidences = [conf for num, conf, _ in self.predictions_buffer if num == bib_number]
            avg_confidence = np.mean(confidences)
            return bib_number, avg_confidence
        else:
            return None, 0.0

    def _weighted_vote(self) -> Tuple[Optional[str], float]:
        """加权投票（根据置信度和时间）"""
        if not self.predictions_buffer:
            return None, 0.0

        # 计算每个号码的加权分数
        scores = defaultdict(list)

        for bib_number, confidence, timestamp in self.predictions_buffer:
            # 时间权重：越新的预测权重越高
            time_weight = 1.0 + (timestamp - self.predictions_buffer[0][2]) * 0.1

            # 综合得分 = 置信度 × 时间权重
            weighted_score = confidence * time_weight

            scores[bib_number].append(weighted_score)

        # 计算每个号码的总分和平均分
        final_scores = {}
        for bib_number, score_list in scores.items():
            final_scores[bib_number] = {
                'total': sum(score_list),
                'avg': np.mean(score_list),
                'count': len(score_list)
            }

        # 选择总分最高且投票数足够的号码
        valid_candidates = {k: v for k, v in final_scores.items()
                          if v['count'] >= self.min_votes}

        if not valid_candidates:
            return None, 0.0

        best_bib = max(valid_candidates.items(), key=lambda x: x[1]['total'])[0]
        avg_confidence = valid_candidates[best_bib]['avg']

        return best_bib, avg_confidence

    def _confidence_vote(self) -> Tuple[Optional[str], float]:
        """基于置信度的投票（选择平均置信度最高的）"""
        if not self.predictions_buffer:
            return None, 0.0

        # 按号码分组
        grouped = defaultdict(list)
        for bib_number, confidence, _ in self.predictions_buffer:
            grouped[bib_number].append(confidence)

        # 计算每个号码的平均置信度
        avg_confidences = {}
        for bib_number, confidences in grouped.items():
            if len(confidences) >= self.min_votes:
                avg_confidences[bib_number] = np.mean(confidences)

        if not avg_confidences:
            return None, 0.0

        # 选择平均置信度最高的
        best_bib = max(avg_confidences.items(), key=lambda x: x[1])

        return best_bib[0], best_bib[1]

    def reset(self):
        """重置缓冲区"""
        self.predictions_buffer = []
        self.frame_counter = 0
        self.last_valid_frame = 0

    def get_buffer_stats(self) -> dict:
        """获取缓冲区统计信息"""
        if not self.predictions_buffer:
            return {
                'buffer_size': 0,
                'unique_numbers': 0,
                'avg_confidence': 0.0,
                'most_common': None
            }

        numbers = [pred[0] for pred in self.predictions_buffer]
        confidences = [pred[1] for pred in self.predictions_buffer]

        counter = Counter(numbers)
        most_common = counter.most_common(1)[0] if counter else None

        return {
            'buffer_size': len(self.predictions_buffer),
            'unique_numbers': len(set(numbers)),
            'avg_confidence': np.mean(confidences),
            'most_common': most_common,
            'distribution': dict(counter)
        }


class BibRecognitionPipeline:
    """完整的号码牌识别流程（解码 + 投票）"""

    def __init__(self, min_number=1, max_number=99,
                 min_confidence=0.8, window_size=5,
                 voting_strategy='weighted'):
        """
        Args:
            min_number: 最小号码
            max_number: 最大号码
            min_confidence: 最小置信度
            window_size: 投票窗口大小
            voting_strategy: 投票策略
        """
        self.decoder = BibConstrainedDecoder(min_number, max_number, min_confidence)
        self.voter = MultiFrameVoting(window_size=window_size,
                                       voting_strategy=voting_strategy)

    def process_frame(self, pred_text: str, confidence: float) -> Tuple[Optional[str], float, dict]:
        """
        处理单帧识别结果

        Args:
            pred_text: 原始预测文本
            confidence: 预测置信度

        Returns:
            (当前最佳号码, 综合置信度, 统计信息)
        """
        # 步骤1: 约束解码
        decoded_number, adjusted_confidence = self.decoder.decode(pred_text, confidence)

        # 步骤2: 添加到投票缓冲
        self.voter.add_prediction(decoded_number, adjusted_confidence)

        # 步骤3: 投票
        voted_number, voted_confidence = self.voter.vote()

        # 步骤4: 获取统计信息
        stats = self.voter.get_buffer_stats()
        stats['raw_pred'] = pred_text
        stats['decoded'] = decoded_number
        stats['final'] = voted_number

        return voted_number, voted_confidence, stats

    def reset(self):
        """重置流程"""
        self.voter.reset()


# 使用示例
if __name__ == '__main__':
    # 示例1: 单帧约束解码
    print("=" * 50)
    print("示例1: 约束解码")
    print("=" * 50)

    decoder = BibConstrainedDecoder()

    test_cases = [
        ("42", 0.95),      # 正常
        ("7", 0.90),       # 单个数字
        ("123", 0.85),     # 超长
        ("05", 0.92),      # 05号
        ("abc42xyz", 0.88),  # 包含非数字
        ("100", 0.90),     # 超出范围
    ]

    for pred, conf in test_cases:
        result, adj_conf = decoder.decode(pred, conf)
        print(f"输入: '{pred}' (conf={conf:.2f}) -> 输出: '{result}' (conf={adj_conf:.2f})")

    # 示例2: 多帧投票
    print("\n" + "=" * 50)
    print("示例2: 多帧投票")
    print("=" * 50)

    voter = MultiFrameVoting(window_size=5, voting_strategy='weighted', min_votes=3)

    # 模拟连续帧的识别结果
    frame_results = [
        ("42", 0.85),
        ("42", 0.90),
        ("43", 0.75),  # 噪声
        ("42", 0.88),
        ("42", 0.92),
        ("41", 0.70),  # 噪声
        ("42", 0.95),
    ]

    for i, (pred, conf) in enumerate(frame_results):
        voter.add_prediction(pred, conf)
        result, voted_conf = voter.vote()
        stats = voter.get_buffer_stats()

        print(f"帧 {i+1}: 输入='{pred}' (conf={conf:.2f}) | "
              f"投票结果='{result}' (conf={voted_conf:.2f}) | "
              f"缓冲={stats['buffer_size']} | 分布={stats['distribution']}")

    # 示例3: 完整流程
    print("\n" + "=" * 50)
    print("示例3: 完整识别流程")
    print("=" * 50)

    pipeline = BibRecognitionPipeline(window_size=5, voting_strategy='weighted')

    # 模拟实时识别
    simulation_frames = [
        ("42", 0.85),
        ("4z", 0.60),  # 低质量
        ("42", 0.90),
        ("42", 0.88),
        ("43", 0.75),  # 误识别
        ("42", 0.92),
    ]

    print("\n实时识别模拟:")
    for i, (pred, conf) in enumerate(simulation_frames):
        final_number, final_conf, stats = pipeline.process_frame(pred, conf)

        print(f"帧 {i+1}: 原始='{stats['raw_pred']}' -> "
              f"解码='{stats['decoded']}' -> "
              f"最终='{final_number}' (置信度={final_conf:.2f})")

    print("\n✅ 所有示例完成!")
