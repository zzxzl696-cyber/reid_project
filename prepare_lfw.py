"""
prepare_lfw.py - LFW 数据集预处理
====================================
将 LFW 整理为 TripletDataset 所需目录结构

LFW 原始结构:
  lfw-deepfunneled/ (或 lfw/)
    Aaron_Eckhart/
      Aaron_Eckhart_0001.jpg
    George_W_Bush/
      George_W_Bush_0001.jpg
      George_W_Bush_0002.jpg
      ...

输出结构:
  data/train/   - 每人前 N-2 张, 用于 Triplet 训练
  data/register/- 每人倒数第 2 张, 模拟注册照
  data/test/    - 每人最后 1 张, 模拟来访测试

过滤策略:
  只保留图片数 >= MIN_IMGS 的人 (保证能构成三元组)
  LFW 中 >= 5 张的约有 1140 人, 足够训练
"""

import os
import sys
import shutil
from collections import defaultdict

# LFW 解压后可能的目录名
LFW_CANDIDATES = ['lfw-deepfunneled', 'lfw']
MIN_IMGS = 5   # 每人至少需要的图片数


def find_lfw_root():
    for name in LFW_CANDIDATES:
        if os.path.isdir(name):
            return name
    return None


def prepare(lfw_root, output_root='data', min_imgs=MIN_IMGS):
    print('=' * 55)
    print('  LFW 数据预处理 → TripletDataset 格式')
    print('=' * 55)

    if not os.path.isdir(lfw_root):
        print(f'[ERROR] 未找到 LFW 目录: {lfw_root}')
        print('  请先运行: python download_lfw.py')
        return False

    # ---- 扫描所有人物目录 ----
    print(f'\n[Step 1] 扫描 {lfw_root}/ ...')
    persons = {}
    all_count = 0

    for person in sorted(os.listdir(lfw_root)):
        person_dir = os.path.join(lfw_root, person)
        if not os.path.isdir(person_dir):
            continue
        imgs = sorted([
            os.path.join(person_dir, f)
            for f in os.listdir(person_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        all_count += len(imgs)
        if len(imgs) >= min_imgs:
            persons[person] = imgs

    total_persons_raw = len(os.listdir(lfw_root))
    print(f'  总人物数: {total_persons_raw}')
    print(f'  总图片数: {all_count}')
    print(f'  有效人物 (>={min_imgs}张): {len(persons)}')
    print(f'  有效图片: {sum(len(v) for v in persons.values())}')

    if len(persons) < 10:
        print(f'[ERROR] 有效人物数过少 ({len(persons)}), 请检查 LFW 目录')
        return False

    # ---- 清理旧数据 (只删 LFW 生成的, 保留 webcam 采集的) ----
    print('\n[Step 2] 清理旧 LFW 数据 ...')
    for split in ('train', 'register', 'test'):
        dst = os.path.join(output_root, split)
        if not os.path.isdir(dst):
            continue
        removed = 0
        for d in os.listdir(dst):
            full = os.path.join(dst, d)
            # LFW 目录名含下划线且首字母大写 (如 George_Bush)
            # webcam 采集的目录名全小写 (如 zhengzhilon)
            if os.path.isdir(full) and '_' in d and d[0].isupper():
                shutil.rmtree(full)
                removed += 1
        if removed:
            print(f'  {split}: 删除旧数据 {removed} 个目录')

    # ---- 分割并复制 ----
    print('\n[Step 3] 生成 train / register / test 分割 ...')
    for person, imgs in sorted(persons.items()):
        # train: 除最后2张
        train_imgs = imgs[:-2]
        reg_imgs   = imgs[-2:-1]   # 注册: 倒数第2张
        test_imgs  = imgs[-1:]     # 测试: 最后1张

        for split, split_imgs in [('train', train_imgs),
                                   ('register', reg_imgs),
                                   ('test', test_imgs)]:
            dst_dir = os.path.join(output_root, split, person)
            os.makedirs(dst_dir, exist_ok=True)
            for i, src_path in enumerate(split_imgs):
                ext = os.path.splitext(src_path)[1]
                dst_path = os.path.join(dst_dir, f'{i+1:03d}{ext}')
                shutil.copy2(src_path, dst_path)

    # ---- 统计 ----
    print('\n[完成] 数据分割结果:')
    for split in ('train', 'register', 'test'):
        dst = os.path.join(output_root, split)
        if not os.path.isdir(dst):
            continue
        ids = [d for d in os.listdir(dst)
               if os.path.isdir(os.path.join(dst, d))]
        imgs = sum(len(os.listdir(os.path.join(dst, d))) for d in ids)
        print(f'  {split:10s}: {len(ids):5d} 人, {imgs:6d} 张图片')

    print(f'\n[下一步] 开始训练:')
    print(f'  python train.py')
    return True


if __name__ == '__main__':
    lfw_root = sys.argv[1] if len(sys.argv) > 1 else find_lfw_root()
    if lfw_root is None:
        print('[ERROR] 未找到 LFW 数据目录')
        print('  请先运行: python download_lfw.py')
        sys.exit(1)
    prepare(lfw_root)
