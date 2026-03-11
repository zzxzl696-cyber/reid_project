"""
realtime.py - 实时人脸重识别门禁系统
========================================
核心原理: Siamese 网络 + Triplet Loss (与叶锋 2020 论文完全一致)
区别:     输入从行人全身(128x64) 改为人脸(112x112)
数据集:   LFW (Labeled Faces in the Wild, 5749人)

人脸重识别 vs 行人重识别:
  相同: Siamese共享权重、Triplet Loss、余弦相似度、L2归一化嵌入
  不同: 检测区域 (人脸 vs 全身)、输入尺寸 (112x112 vs 128x64)

操作:
  R - 注册新用户 (按空格拍照, 支持多张)
  Q - 退出
"""

import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from model import SiameseReID

# ---- 配置 ----
REGISTER_DIR = 'data/realtime_register'
CHECKPOINT   = 'checkpoints/reid_model.pth'
THRESHOLD    = 0.60    # 余弦相似度阈值, 训练完后用 diagnose.py 诊断再调整
DEBUG_SIM    = True    # 显示每个注册人的实时相似度
N_REGISTER   = 8      # 注册时采集张数

# 人脸标准输入: 112x112 (FaceNet/ArcFace 业界标准)
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ======== 人脸检测 ========

def make_face_detector():
    """
    创建 OpenCV Haar 级联人脸检测器
    使用 OpenCV 内置模型, 无需额外下载
    """
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print('[ERROR] Haar 级联分类器加载失败')
        sys.exit(1)
    return detector


def crop_face(frame, detector):
    """
    检测并裁剪最大的正面人脸

    Returns:
        face_crop: BGR 图像 (numpy array) 或 None
        box:       (x, y, w, h) 原始检测框, 或 None
    """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return None, None

    # 取面积最大的人脸
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    # 扩边 20% 包含额头和下巴, 更完整的人脸区域
    pad = int(max(w, h) * 0.20)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x + w + pad)
    y2 = min(frame.shape[0], y + h + pad)

    face_crop = frame[y1:y2, x1:x2]
    return face_crop, (x, y, w, h)


# ======== 模型加载 & 特征提取 ========

def load_model():
    if not os.path.exists(CHECKPOINT):
        print(f'[ERROR] 模型文件不存在: {CHECKPOINT}')
        print('  请先训练: python train.py')
        sys.exit(1)
    ckpt  = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    model = SiameseReID(embed_dim=ckpt.get('embed_dim', 128))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def extract_feature(model, img_bgr):
    """从 OpenCV BGR 人脸图像提取 L2 归一化特征向量"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    tensor  = IMG_TRANSFORM(pil_img).unsqueeze(0)
    with torch.no_grad():
        feat = model(tensor)
    return feat


# ======== 图库管理 ========

def build_gallery(model):
    """
    从注册目录读取每个人的所有照片, 提取特征后取平均
    平均特征 → 再 L2 归一化 = 该人在嵌入空间的"中心点"
    """
    gallery = {}
    if not os.path.isdir(REGISTER_DIR):
        return gallery

    for name in sorted(os.listdir(REGISTER_DIR)):
        person_dir = os.path.join(REGISTER_DIR, name)
        if not os.path.isdir(person_dir):
            continue
        feats = []
        for f in sorted(os.listdir(person_dir)):
            if f.lower().endswith(('.jpg', '.png')):
                img = cv2.imread(os.path.join(person_dir, f))
                if img is not None:
                    feats.append(extract_feature(model, img))
        if feats:
            avg             = torch.mean(torch.cat(feats, dim=0), dim=0, keepdim=True)
            gallery[name]   = torch.nn.functional.normalize(avg, p=2, dim=1)

    return gallery


# ======== 注册 ========

def register_person(model, cap, detector):
    """注册新用户: 拍 N_REGISTER 张人脸照"""
    print('\n--- 注册模式 ---')
    name = input('请输入姓名 (英文/拼音): ').strip()
    if not name:
        print('已取消')
        return

    save_dir = os.path.join(REGISTER_DIR, name)
    os.makedirs(save_dir, exist_ok=True)
    existing = len([f for f in os.listdir(save_dir) if f.endswith('.jpg')])

    print(f'为 [{name}] 采集 {N_REGISTER} 张人脸照...')
    print('  请正对摄像头, 保持面部清晰')
    print('  按 空格键 拍照, 按 Q 提前结束')

    count = 0
    while count < N_REGISTER:
        ret, frame = cap.read()
        if not ret:
            break

        display  = frame.copy()
        face_img, box = crop_face(frame, detector)

        if box is not None:
            x, y, w, h = box
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(display, 'Face detected', (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        else:
            cv2.putText(display, '未检测到人脸, 请正对摄像头',
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)

        cv2.putText(display, f'注册: {name}  [{count}/{N_REGISTER}]',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, 'SPACE=拍照  Q=结束',
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow('Siamese 人脸重识别 - 门禁系统', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if face_img is None:
                print('  [!] 未检测到人脸, 请调整位置后重试')
                continue
            count += 1
            fname = f'{existing + count:03d}.jpg'
            cv2.imwrite(os.path.join(save_dir, fname), face_img)
            print(f'  已保存: {fname}  ({count}/{N_REGISTER})')
        elif key == ord('q'):
            break

    print(f'已注册 [{name}]: {count} 张人脸照片')


# ======== 识别主循环 ========

def recognize_loop(model, cap, detector, gallery):
    """实时人脸重识别循环"""
    print('\n--- 识别模式 ---')
    print(f'已注册人数: {len(gallery)}')
    print(f'当前阈值:   {THRESHOLD}  (修改顶部 THRESHOLD 调整)')
    print('按 Q 退出, 按 R 注册新用户')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display  = frame.copy()
        face_img, box = crop_face(frame, detector)
        all_sims = {}

        if face_img is not None and len(gallery) > 0:
            feat      = extract_feature(model, face_img)
            best_name = 'UNKNOWN'
            best_sim  = -1.0

            for name, gfeat in gallery.items():
                sim = torch.cosine_similarity(feat, gfeat).item()
                all_sims[name] = sim
                if sim > best_sim:
                    best_sim  = sim
                    best_name = name if sim >= THRESHOLD else 'UNKNOWN'

            color = (0, 255, 0) if best_name != 'UNKNOWN' else (0, 0, 255)
            result_text = ('PASS' if best_name != 'UNKNOWN' else 'DENY')
            label = f'{best_name}  {result_text}'

            # 人脸框 + 身份标签
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
                cv2.putText(display, f'{label} ({best_sim:.2f})',
                            (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            # 调试面板: 实时显示所有注册人的相似度
            if DEBUG_SIM and all_sims:
                dy = 90
                cv2.putText(display, f'[Sim] threshold={THRESHOLD:.2f}',
                            (10, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (200, 200, 0), 1)
                dy += 20
                for pname, psim in sorted(all_sims.items(), key=lambda kv: -kv[1]):
                    bar_color = (0, 220, 0) if psim >= THRESHOLD else (120, 120, 120)
                    cv2.putText(display, f'  {pname}: {psim:.3f}',
                                (10, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                bar_color, 1)
                    dy += 18

        elif face_img is not None and len(gallery) == 0:
            if box is not None:
                x, y, w, h = box
                cv2.rectangle(display, (x, y), (x+w, y+h), (255, 255, 0), 2)
            cv2.putText(display, '图库为空 - 按 R 注册',
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 0), 2)
        else:
            cv2.putText(display, '未检测到人脸',
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (128, 128, 128), 1)

        # 状态栏
        cv2.putText(display,
                    f'已注册: {len(gallery)} 人 | 阈值: {THRESHOLD}',
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow('Siamese 人脸重识别 - 门禁系统', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            register_person(model, cap, detector)
            gallery = build_gallery(model)
            print(f'图库已更新: {len(gallery)} 人')


# ======== 主程序 ========

def main():
    print('=' * 55)
    print('  Siamese 人脸重识别 - 门禁系统')
    print('  原理: Siamese + Triplet Loss (叶锋 2020)')
    print('  数据: LFW (5749人, 112x112 人脸图像)')
    print('=' * 55)

    model = load_model()
    print('[模型] 加载成功')

    detector = make_face_detector()
    print('[检测] Haar 人脸检测器就绪')

    gallery = build_gallery(model)
    print(f'[图库] 已注册 {len(gallery)} 人')

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print('[ERROR] 无法打开摄像头')
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print('[摄像头] 就绪')

    if len(gallery) == 0:
        print('\n图库为空, 开始注册...')
        register_person(model, cap, detector)
        gallery = build_gallery(model)

    recognize_loop(model, cap, detector, gallery)

    cap.release()
    cv2.destroyAllWindows()
    print('\n程序结束')


if __name__ == '__main__':
    main()
