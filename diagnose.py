"""
diagnose.py - 模型判别能力诊断工具
=====================================
检测模型是否能有效区分不同人脸

输出:
  - 同人相似度 (应接近 1.0)
  - 异人相似度 (应明显低于同人)
  - 判别间距    (越大越好, < 0.05 说明模型失效)
  - 建议阈值
"""

import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import SiameseReID

CHECKPOINT = 'checkpoints/reid_model.pth'
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((112, 112)),   # 人脸版标准尺寸
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def load_model():
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    model = SiameseReID(embed_dim=ckpt.get('embed_dim', 128))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def extract_feature(model, img_path):
    img = Image.open(img_path).convert('RGB')
    tensor = IMG_TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        return model(tensor)


def load_gallery_feats(model, gallery_dir):
    """从 gallery 目录加载每个人的所有特征向量"""
    persons = {}
    if not os.path.isdir(gallery_dir):
        return persons
    for name in sorted(os.listdir(gallery_dir)):
        person_dir = os.path.join(gallery_dir, name)
        if not os.path.isdir(person_dir):
            continue
        feats = []
        for f in sorted(os.listdir(person_dir)):
            if f.lower().endswith(('.jpg', '.png', '.pgm')):
                path = os.path.join(person_dir, f)
                feats.append(extract_feature(model, path))
        if feats:
            persons[name] = feats
    return persons


def compute_similarity_stats(persons):
    """计算同人/异人相似度统计"""
    names = list(persons.keys())
    same_sims = []
    diff_sims = []

    for name in names:
        feats = persons[name]
        # 同人对: 同一人不同照片之间
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                sim = torch.cosine_similarity(feats[i], feats[j]).item()
                same_sims.append(sim)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            feats_i = persons[names[i]]
            feats_j = persons[names[j]]
            for fi in feats_i:
                for fj in feats_j:
                    sim = torch.cosine_similarity(fi, fj).item()
                    diff_sims.append(sim)

    return same_sims, diff_sims


def diagnose_directory(model, data_dir, label):
    persons = load_gallery_feats(model, data_dir)
    if len(persons) < 2:
        print(f'  [{label}] 不足2人, 跳过 (当前: {len(persons)}人)')
        return None, None

    same_sims, diff_sims = compute_similarity_stats(persons)
    if not same_sims or not diff_sims:
        print(f'  [{label}] 数据不足, 每人需要 >= 2 张图')
        return None, None

    same_mean = np.mean(same_sims)
    diff_mean = np.mean(diff_sims)
    diff_max = np.max(diff_sims)
    gap = same_mean - diff_mean

    print(f'\n  [{label}] {len(persons)} 人, {len(same_sims)} 同人对, {len(diff_sims)} 异人对')
    print(f'    同人相似度:  mean={same_mean:.3f}  min={np.min(same_sims):.3f}  max={np.max(same_sims):.3f}')
    print(f'    异人相似度:  mean={diff_mean:.3f}  min={np.min(diff_sims):.3f}  max={diff_max:.3f}')
    print(f'    判别间距:    {gap:.3f}', end='  ')

    if gap < 0.05:
        print('⚠ 过小! 模型无法有效区分不同人')
    elif gap < 0.15:
        print('△ 较小, 识别可能不稳定')
    else:
        print('✓ 正常')

    # 建议阈值: 异人最大相似度的上方一点
    suggested = diff_max + (gap * 0.3)
    suggested = min(suggested, same_mean - 0.02)
    print(f'    建议阈值:    {suggested:.3f}  (当前 realtime.py 中为 0.55)')

    return gap, suggested


def main():
    print('=' * 55)
    print('  模型判别能力诊断')
    print('=' * 55)

    model = load_model()
    print('[模型] 加载成功')

    # 1. 诊断 AT&T 测试集 (训练域)
    print('\n--- 诊断 1: AT&T 测试集 (训练域) ---')
    gap_att, _ = diagnose_directory(model, 'data/test', 'AT&T test')

    # 2. 诊断 AT&T 注册集 (训练域)
    print('\n--- 诊断 2: AT&T 注册集 (训练域) ---')
    diagnose_directory(model, 'data/register', 'AT&T register')

    # 3. 诊断真实摄像头注册库 (推理域)
    print('\n--- 诊断 3: 摄像头注册库 (推理域) ---')
    gap_cam, suggested_cam = diagnose_directory(
        model, 'data/realtime_register', 'realtime gallery')

    # 结论
    print('\n' + '=' * 55)
    print('  诊断结论')
    print('=' * 55)

    if gap_att is not None and gap_cam is not None:
        if gap_att > 0.10 and gap_cam < 0.05:
            print('''
  ✗ 确认: 训练-推理域不匹配 (Domain Mismatch)
    模型在 AT&T 灰度实验室图片上有效,
    但对真实摄像头彩色人脸失去判别能力。

  原因: 模型仅用 AT&T 数据 (40人, 灰度, 实验室) 训练,
        从未见过真实摄像头 RGB 人脸, 导致所有真实
        人脸在嵌入空间聚集 → 余弦相似度虚高。

  修复步骤:
    1. 用摄像头采集 >= 2 人的真实人脸:
         python collect_faces.py 你的名字
         python collect_faces.py 另一个人名字
       (每人建议采集 15 张, 多角度、变换表情)

    2. 重新训练:
         python train.py

    3. 重新注册并运行:
         python realtime.py  (按 R 重新注册)
''')
        elif gap_att is not None and gap_att < 0.05:
            print('''
  ✗ 模型在训练域也失效 (训练未收敛)
    请检查训练数据是否满足:
      - >= 2 个人物目录
      - 每个目录 >= 2 张图片
    然后重新运行: python train.py
''')
    elif gap_att is not None and gap_att > 0.10:
        print('''
  ✓ 模型在 AT&T 测试集上正常
  ✗ 摄像头注册库人数不足, 无法诊断推理域

  建议: 先用摄像头采集 >= 2 人后再次诊断
          python collect_faces.py 你的名字
          python collect_faces.py 另一个人名字
''')
    else:
        print('  数据不足, 请先准备测试数据')

    print('=' * 55)


if __name__ == '__main__':
    main()
