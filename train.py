"""
train.py - Triplet Loss 训练脚本
==================================
对标论文: 叶锋, 基于Siamese网络的行人重识别方法, 2020

训练流程:
  1. 加载三元组数据 (anchor, positive, negative)
  2. 三张图通过同一个Siamese网络得到3个特征向量
  3. 计算 Triplet Loss:
     Loss = max(d(a,p) - d(a,n) + margin, 0)
     含义: 同类距离 d(a,p) 要比异类距离 d(a,n) 至少小 margin
  4. 反向传播更新网络参数
  5. 重复直到收敛

面试要点:
  Q: Triplet Loss 的 margin 是什么意思?
  A: margin 是安全间距。不仅要求同类比异类近,
     还要求至少近一个 margin 的距离,
     防止特征空间中同类和异类距离太接近导致误判。

  Q: 训练不收敛怎么办?
  A: 1) 降低学习率  2) 增大margin  3) 用困难样本挖掘(Hard Mining)
     导师2022年无监督ReID论文就用了更高级的采样策略。
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # 无GUI环境也能保存图片
import matplotlib.pyplot as plt

from model import SiameseReID
from dataset import TripletDataset


def train(data_dir='data/train', epochs=30, batch_size=16,
          lr=0.0001, margin=0.3, embed_dim=128, save_dir='checkpoints'):
    """
    训练 Siamese ReID 模型

    Args:
        data_dir:   训练数据目录
        epochs:     训练轮数
        batch_size: 批大小
        lr:         学习率
        margin:     Triplet Loss 的 margin
        embed_dim:  嵌入向量维度
        save_dir:   模型保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    # ---- 1. 准备数据 ----
    dataset = TripletDataset(data_dir, is_train=True)
    if len(dataset.pids) < 2:
        print('[ERROR] Need >= 2 persons, each with >= 2 images')
        print(f'  Run first: python collect_faces.py')
        sys.exit(1)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,           # 多进程加载, 显著提升 CPU/GPU 利用率
        persistent_workers=True, # worker 常驻, 避免每 epoch 重启开销
        pin_memory=True,         # 页锁定内存, GPU 模式下加速数据传输
        drop_last=True
    )

    # ---- 2. 初始化模型 ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseReID(embed_dim=embed_dim).to(device)
    print(f'[Train] Device: {device}')
    print(f'[Train] Parameters: {sum(p.numel() for p in model.parameters()):,}')

    # ---- 3. 损失函数和优化器 ----
    # Triplet Margin Loss: L = max(d(a,p) - d(a,n) + margin, 0)
    criterion = nn.TripletMarginLoss(margin=margin, p=2)

    # Adam优化器, 骨干网络用较小学习率(已预训练), 嵌入层用正常学习率
    optimizer = torch.optim.Adam([
        {'params': model.backbone.parameters(), 'lr': lr * 0.1},  # 骨干: 微调
        {'params': model.embed.parameters(), 'lr': lr}            # 嵌入层: 正常
    ])

    # ---- 4. 训练循环 ----
    losses = []

    print(f'\n[Train] Start: {epochs} epochs, {len(loader)} batches/epoch')
    print('=' * 50)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for anchor, positive, negative in loader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            # 前向传播: 3张图通过同一网络(共享权重)
            feat_a = model(anchor)       # 锚点特征
            feat_p = model(positive)     # 正样本特征
            feat_n = model(negative)     # 负样本特征

            # 计算 Triplet Loss
            loss = criterion(feat_a, feat_p, feat_n)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        # 记录平均损失
        avg_loss = epoch_loss / max(num_batches, 1)
        losses.append(avg_loss)

        # 每5轮打印一次, 最后一轮也打印
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            # 计算当前批次的正负样本平均距离, 直观观察训练效果
            with torch.no_grad():
                d_pos = torch.nn.functional.pairwise_distance(feat_a, feat_p).mean().item()
                d_neg = torch.nn.functional.pairwise_distance(feat_a, feat_n).mean().item()
            print(f'Epoch [{epoch+1:3d}/{epochs}]  '
                  f'Loss: {avg_loss:.4f}  '
                  f'd(a,p): {d_pos:.3f}  '
                  f'd(a,n): {d_neg:.3f}  '
                  f'gap: {d_neg - d_pos:.3f}')

    print('=' * 50)

    # ---- 5. 保存模型 ----
    model_path = os.path.join(save_dir, 'reid_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'embed_dim': embed_dim,
        'epochs': epochs,
    }, model_path)
    print(f'[Save] Model saved: {model_path}')

    # ---- 6. 绘制训练曲线 ----
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, 'b-o', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Triplet Loss')
    plt.title('Training Loss Curve (Siamese ReID)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    curve_path = os.path.join(save_dir, 'loss_curve.png')
    plt.savefig(curve_path, dpi=150)
    print(f'[Save] Loss curve: {curve_path}')

    return model


if __name__ == '__main__':
    # LFW 人脸数据集训练配置
    # 数据规模: ~1140 个ID (过滤>=5张后), ~7000 张训练图
    # 输入: 112x112 人脸图像 (由 dataset.py 的 transform 保证)
    train(
        data_dir='data/train',
        epochs=40,        # LFW 规模适中, 40 epoch 充分收敛
        batch_size=32,    # 每 batch 含足够多的负样本对
        lr=0.0001,
        margin=0.3,       # Triplet margin, 与论文一致
        embed_dim=128     # 嵌入维度, 与论文一致
    )
