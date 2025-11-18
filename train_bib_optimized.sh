#!/bin/bash
# 号码牌识别优化训练脚本 (01-99)
# 使用轻量级配置: None-VGG-None-CTC

CUDA_VISIBLE_DEVICES=0 python train.py \
--train_data data_lmdb_release/training \
--valid_data data_lmdb_release/validation \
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
--lr 1.0 \
--rho 0.95 \
--eps 1e-8 \
--grad_clip 5 \
--workers 8 \
--exp_name bib_recognition_optimized \
--saved_model ''
