"""
collect_faces.py - 摄像头人脸采集工具
======================================
用电脑摄像头采集训练/注册用的人脸照片

使用方法:
  python collect_faces.py              # 交互模式, 提示输入人名
  python collect_faces.py zhangsan     # 直接指定人名
  python collect_faces.py zhangsan 20  # 指定人名和采集张数

操作:
  - 按 空格键 拍一张照片
  - 按 q 键  结束采集

照片保存到:
  data/train/人名/001.jpg, 002.jpg, ...
  同时复制一份到 data/register/人名/ (用于注册库)
"""

import os
import sys
import shutil

try:
    import cv2
except ImportError:
    print('[错误] 需要安装 opencv-python:')
    print('  pip install opencv-python')
    sys.exit(1)


def collect(person_name, max_count=15, camera_id=0):
    """
    采集一个人的照片

    Args:
        person_name: 人名(用作文件夹名)
        max_count:   最大采集张数
        camera_id:   摄像头编号(默认0)
    """
    # 创建保存目录
    train_dir = os.path.join('data', 'train', person_name)
    register_dir = os.path.join('data', 'register', person_name)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(register_dir, exist_ok=True)

    # 统计已有照片数
    existing = len([f for f in os.listdir(train_dir)
                    if f.endswith(('.jpg', '.png'))])

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f'[错误] 无法打开摄像头 {camera_id}')
        return

    # 加载 OpenCV 自带的人脸检测器 (Haar 级联分类器)
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    count = existing
    print(f'\n[采集] 人名: {person_name}')
    print(f'[采集] 已有 {existing} 张, 目标 {existing + max_count} 张')
    print(f'[操作] 空格=拍照, q=退出\n')

    while count < existing + max_count:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # 人脸检测 (灰度图)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        # 画人脸框
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # 显示状态
        cv2.putText(display, f'{person_name}: {count}/{existing + max_count}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, 'SPACE=capture, Q=quit',
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow('Face Collection', display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            # 空格键: 保存照片
            if len(faces) == 0:
                print('  [!] 未检测到人脸, 请调整位置')
                continue

            # 取最大的人脸区域
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

            # 扩大裁剪区域 (加20%边距)
            pad = int(max(w, h) * 0.2)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(frame.shape[1], x + w + pad)
            y2 = min(frame.shape[0], y + h + pad)
            face_img = frame[y1:y2, x1:x2]

            count += 1
            fname = f'{count:03d}.jpg'

            # 保存到训练集
            cv2.imwrite(os.path.join(train_dir, fname), face_img)

            # 前几张同时保存到注册库
            if count <= existing + 5:
                cv2.imwrite(os.path.join(register_dir, fname), face_img)

            print(f'  [OK] 已保存: {fname}  ({count}/{existing + max_count})')

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    actual = count - existing
    print(f'\n[完成] {person_name}: 本次采集 {actual} 张')
    print(f'  训练集: {train_dir}/')
    print(f'  注册库: {register_dir}/')


def main():
    print('=' * 50)
    print('  人脸采集工具 - Siamese ReID 项目')
    print('=' * 50)

    if len(sys.argv) >= 2:
        person_name = sys.argv[1]
        max_count = int(sys.argv[2]) if len(sys.argv) >= 3 else 15
    else:
        person_name = input('\n请输入人名 (英文/拼音): ').strip()
        if not person_name:
            print('人名不能为空')
            return
        max_count_str = input('采集张数 (默认15): ').strip()
        max_count = int(max_count_str) if max_count_str else 15

    collect(person_name, max_count)

    print('\n[下一步]')
    print(f'  1. 再采集其他人: python collect_faces.py <另一个人名>')
    print(f'  2. 至少采集2个人后, 开始训练: python train.py')


if __name__ == '__main__':
    main()
