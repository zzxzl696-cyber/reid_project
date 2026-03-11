"""
dataset.py - 三元组数据集加载器
================================
对标论文: Triplet采样策略

核心思想:
  每次从数据集中取出3张图片:
    - Anchor   (锚点): 基准图片
    - Positive (正样本): 和Anchor是同一个人的另一张图
    - Negative (负样本): 和Anchor是不同人的图

  目录结构要求:
    data/train/
      person_01/
        001.jpg
        002.jpg
        003.jpg
      person_02/
        001.jpg
        002.jpg
      ...

面试要点:
  Q: 为什么用三元组而不是成对(pair)?
  A: 三元组同时包含正负样本的相对关系,
     训练时能直接优化 "同类距离 < 异类距离" 这个目标,
     比成对训练收敛更快、效果更好。

  Q: 数据量不够怎么办?
  A: 数据增强 — 随机裁剪、水平翻转、颜色抖动等,
     相当于从有限的照片中生成更多训练样本。
"""

import os
import random
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class TripletDataset(Dataset):
    """
    三元组数据集

    每次 __getitem__ 返回 (anchor, positive, negative) 三张图的Tensor
    """

    def __init__(self, root_dir, is_train=True):
        """
        Args:
            root_dir: 数据根目录, 下面每个子文件夹是一个人
            is_train: True=训练模式(有数据增强), False=测试模式
        """
        self.root = root_dir

        # ---- 数据增强 ----
        # 训练时: 随机裁剪+翻转+颜色抖动 → 增加数据多样性
        # 测试时: 只做resize和归一化
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),           # 稍大于目标尺寸
                transforms.RandomCrop((112, 112)),        # 随机裁剪到目标尺寸 (人脸标准: 112x112)
                transforms.RandomHorizontalFlip(p=0.5),  # 50%概率水平翻转
                transforms.ColorJitter(                  # 颜色抖动
                    brightness=0.2, contrast=0.2,
                    saturation=0.2, hue=0.05             # 人脸hue抖动要小, 避免肤色失真
                ),
                transforms.ToTensor(),
                transforms.Normalize(                    # ImageNet均值/方差
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((112, 112)),           # 人脸标准输入尺寸 112x112
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        # ---- 按人分组加载 ----
        # persons = {"person_01": ["path/001.jpg", "path/002.jpg"], ...}
        self.persons = {}
        if not os.path.isdir(root_dir):
            print(f'[WARN] Dir not found: {root_dir}')
            self.pids = []
            return

        for pid in sorted(os.listdir(root_dir)):
            folder = os.path.join(root_dir, pid)
            if not os.path.isdir(folder):
                continue
            imgs = [
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.pgm'))
            ]
            if len(imgs) >= 2:
                self.persons[pid] = imgs

        self.pids = list(self.persons.keys())

        if len(self.pids) < 2:
            print(f'[WARN] Need >= 2 persons, got: {len(self.pids)}')
            print(f'  Each subfolder in {root_dir} needs >= 2 images')

        total = sum(len(v) for v in self.persons.values())
        print(f'[Dataset] Loaded: {len(self.pids)} persons, {total} images')

    def __len__(self):
        """数据集大小 = 所有图片总数"""
        return max(sum(len(v) for v in self.persons.values()), 1)

    def __getitem__(self, idx):
        """
        返回一个三元组 (anchor, positive, negative)

        采样策略:
          1. 随机选一个人 → anchor_pid
          2. 从这个人的照片里随机取2张 → anchor, positive
          3. 随机选另一个人 → 取1张 → negative
        """
        # 1. 随机选 anchor 的身份
        anchor_pid = random.choice(self.pids)
        anchor_imgs = self.persons[anchor_pid]

        # 2. 同一人取2张不同的照片
        anchor_path, pos_path = random.sample(anchor_imgs, 2)

        # 3. 随机选一个不同的人
        neg_pid = random.choice([p for p in self.pids if p != anchor_pid])
        neg_path = random.choice(self.persons[neg_pid])

        # 4. 读取并变换
        anchor = self.transform(Image.open(anchor_path).convert('RGB'))
        positive = self.transform(Image.open(pos_path).convert('RGB'))
        negative = self.transform(Image.open(neg_path).convert('RGB'))

        return anchor, positive, negative


class GalleryDataset(Dataset):
    """
    图库数据集 (用于测试/注册)

    和 TripletDataset 不同, 这个只返回 (图像, 人名) 对
    用于构建注册特征库或测试匹配
    """

    def __init__(self, root_dir):
        self.transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.samples = []  # [(img_path, person_name), ...]

        if not os.path.isdir(root_dir):
            print(f'[WARN] Dir not found: {root_dir}')
            return

        for pid in sorted(os.listdir(root_dir)):
            folder = os.path.join(root_dir, pid)
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((
                        os.path.join(folder, fname),
                        pid
                    ))

        print(f'[Gallery] Loaded: {len(self.samples)} images')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, name = self.samples[idx]
        img = self.transform(Image.open(path).convert('RGB'))
        return img, name


# ---- 快速验证 ----
if __name__ == '__main__':
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/train'

    dataset = TripletDataset(data_dir, is_train=True)

    if len(dataset.pids) >= 2:
        anchor, positive, negative = dataset[0]
        print(f'Anchor shape:   {anchor.shape}')
        print(f'Positive shape: {positive.shape}')
        print(f'Negative shape: {negative.shape}')
    else:
        print('Not enough data, run collect_faces.py first')
