"""
demo.py - Identity Matching Demo
==================================
Simulates access control: register faces -> test person -> match identity

Pipeline:
  1. Load trained model
  2. Read registered user photos from data/register/, extract features
  3. Read test photos from data/test/, extract features
  4. Compute cosine similarity between test and registered features
  5. similarity > threshold -> PASS, else -> DENY
"""

import os
import sys
import torch
from PIL import Image
from torchvision import transforms

from model import SiameseReID


test_transform = transforms.Compose([
    transforms.Resize((112, 112)),   # 人脸标准输入尺寸 112x112
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model(checkpoint_path='checkpoints/reid_model.pth'):
    if not os.path.exists(checkpoint_path):
        print(f'[ERROR] Model not found: {checkpoint_path}')
        print(f'  Run first: python train.py')
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    embed_dim = checkpoint.get('embed_dim', 128)

    model = SiameseReID(embed_dim=embed_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f'[Model] Loaded, embed_dim={embed_dim}')
    return model


def extract_feature(model, img_path):
    img = Image.open(img_path).convert('RGB')
    tensor = test_transform(img).unsqueeze(0)
    with torch.no_grad():
        feat = model(tensor)
    return feat


def build_gallery(model, register_dir='data/register'):
    gallery = {}

    if not os.path.isdir(register_dir):
        print(f'[ERROR] Dir not found: {register_dir}')
        return gallery

    for person_name in sorted(os.listdir(register_dir)):
        person_dir = os.path.join(register_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        feats = []
        for fname in os.listdir(person_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.pgm')):
                fpath = os.path.join(person_dir, fname)
                feat = extract_feature(model, fpath)
                feats.append(feat)

        if feats:
            avg_feat = torch.mean(torch.cat(feats, dim=0), dim=0, keepdim=True)
            avg_feat = torch.nn.functional.normalize(avg_feat, p=2, dim=1)
            gallery[person_name] = avg_feat
            print(f'  Register: {person_name} ({len(feats)} images)')

    print(f'[Gallery] {len(gallery)} persons registered')
    return gallery


def identify(model, gallery, test_img_path, threshold=0.6):
    test_feat = extract_feature(model, test_img_path)

    best_name = 'UNKNOWN'
    best_sim = -1.0

    for name, reg_feat in gallery.items():
        sim = torch.cosine_similarity(test_feat, reg_feat).item()
        if sim > best_sim:
            best_sim = sim
            if sim >= threshold:
                best_name = name

    return best_name, best_sim


def run_demo():
    print('=' * 55)
    print('  Siamese ReID - Access Control Demo')
    print('  Paper: Ye Feng, Siamese Network for Person ReID, 2020')
    print('=' * 55)

    # 1. Load model
    model = load_model()

    # 2. Build gallery
    print('\n[Step 1] Building registered feature gallery...')
    gallery = build_gallery(model, 'data/register')

    if not gallery:
        print('\n[INFO] Gallery is empty!')
        print('  Put images in data/register/<person_name>/')
        return

    # 3. Test matching
    test_dir = 'data/test'
    print(f'\n[Step 2] Testing identification...')

    if not os.path.isdir(test_dir):
        print(f'  Dir not found: {test_dir}')
        return

    test_images = []
    for root, dirs, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.pgm')):
                test_images.append((os.path.join(root, f),
                                    os.path.basename(root)))  # true label = folder name

    if not test_images:
        print('  No test images found')
        return

    print(f'  {len(test_images)} test images\n')
    print(f'  {"Image":<20} {"True ID":<10} {"Predict":<10} {"Sim":>6} {"Result":>8}')
    print(f'  {"-"*58}')

    correct = 0
    total = 0
    for img_path, true_id in test_images:
        pred_name, sim = identify(model, gallery, img_path, threshold=0.5)
        fname = os.path.basename(img_path)
        hit = 'OK' if pred_name == true_id else 'MISS'
        if pred_name == true_id:
            correct += 1
        total += 1
        print(f'  {fname:<20} {true_id:<10} {pred_name:<10} {sim:>6.3f} {hit:>8}')

    # Rank-1 accuracy
    acc = correct / total * 100 if total > 0 else 0
    print(f'\n  Rank-1 Accuracy: {correct}/{total} = {acc:.1f}%')
    print(f'\n[Done]')


if __name__ == '__main__':
    run_demo()
