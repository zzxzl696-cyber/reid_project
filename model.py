"""
model.py - Siamese ReID 网络模型
=================================
对标论文: 叶锋, 基于Siamese网络的行人重识别方法, 2020

核心思想:
  两个输入图像通过 **同一个** CNN (共享权重) 提取特征,
  然后在嵌入空间中用距离度量判断是否为同一人。

网络结构:
  输入图像 (3x128x64)
      ↓
  ResNet18 骨干网络 (预训练, 迁移学习)
      ↓
  全局平均池化 → 512维向量
      ↓
  全连接层 → 128维嵌入向量
      ↓
  L2归一化 → 单位超球面上的特征点

面试要点:
  Q: 为什么用共享权重?
  A: 保证同一张图片无论走哪个分支, 得到的特征一致。
     这就是 "Siamese (孪生)" 的含义。

  Q: 为什么要L2归一化?
  A: 归一化后特征都在单位球面上, 余弦相似度就等于内积,
     消除了特征幅度的影响, 只关注方向。

  Q: 为什么用预训练的ResNet而不是从头训练?
  A: 迁移学习。ResNet在ImageNet上学到的底层特征(边缘、纹理等)
     是通用的, 我们只需要微调高层特征来适应ReID任务。
"""

import torch
import torch.nn as nn
from torchvision import models


class SiameseReID(nn.Module):
    """
    Siamese 行人重识别网络

    结构: ResNet18 (共享骨干) → FC嵌入层 → L2归一化
    """

    def __init__(self, embed_dim=128):
        """
        Args:
            embed_dim: 嵌入向量维度, 默认128
                       维度越高表达能力越强, 但计算开销也越大
        """
        super().__init__()

        # ---- 骨干网络: 预训练 ResNet18 ----
        # 去掉最后的全连接分类层, 只保留特征提取部分
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # children() 返回: [conv1, bn1, relu, maxpool, layer1-4, avgpool, fc]
        # 我们取到 avgpool 为止 (去掉最后的 fc)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # ---- 嵌入层: 512维 → embed_dim维 ----
        # 将ResNet输出的512维特征压缩到更紧凑的嵌入空间
        self.embed = nn.Sequential(
            nn.Linear(512, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )

    def forward(self, x):
        """
        前向传播: 图像 → 归一化特征向量

        Args:
            x: 输入图像 Tensor, shape = (batch_size, 3, 128, 64)

        Returns:
            归一化后的特征向量, shape = (batch_size, embed_dim)
        """
        # 1. 骨干网络提取特征
        x = self.backbone(x)            # (B, 512, 1, 1)

        # 2. 展平
        x = x.view(x.size(0), -1)       # (B, 512)

        # 3. 映射到嵌入空间
        x = self.embed(x)               # (B, embed_dim)

        # 4. L2归一化 → 特征点落在单位超球面上
        x = nn.functional.normalize(x, p=2, dim=1)

        return x


# ---- 快速验证 ----
if __name__ == '__main__':
    model = SiameseReID(embed_dim=128)

    # 模拟输入: batch=4, 3通道, 128x64像素
    dummy = torch.randn(4, 3, 128, 64)
    output = model(dummy)

    print(f'Input shape:  {dummy.shape}')
    print(f'Output shape: {output.shape}')
    print(f'L2 norm:      {torch.norm(output, dim=1)}')  # should be all 1.0
    print(f'Parameters:   {sum(p.numel() for p in model.parameters()):,}')
    print('Model OK!')
