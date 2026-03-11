"""
download_lfw.py - 下载 LFW 人脸数据集
=========================================
LFW (Labeled Faces in the Wild)
  - 5749 人, 13233 张图, 标准人脸验证基准
  - 免费公开, 无需申请

下载策略 (按优先级自动切换):
  1. HuggingFace 中国镜像 hf-mirror.com (国内推荐)
  2. HuggingFace 官方
  3. UMass 官方 (国内可能受限)
  4. 打印手动下载说明
"""

import os
import sys
import io
import ssl
import urllib.request
import tarfile
import importlib
import importlib.util

ssl._create_default_https_context = ssl._create_unverified_context

LFW_EXTRACT_NAME = 'lfw-deepfunneled'
LFW_TGZ_NAMES   = ['lfw-deepfunneled.tgz', 'lfw.tgz']

DIRECT_SOURCES = [
    {
        'name': 'UMass LFW deep-funneled',
        'url':  'http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz',
        'dst':  'lfw-deepfunneled.tgz',
        'min_mb': 80,
    },
    {
        'name': 'UMass LFW 原版',
        'url':  'http://vis-www.cs.umass.edu/lfw/lfw.tgz',
        'dst':  'lfw.tgz',
        'min_mb': 150,
    },
]


# ======== 检查已有数据 ========

def check_existing():
    """检查是否已解压"""
    for name in [LFW_EXTRACT_NAME, 'lfw']:
        if os.path.isdir(name):
            imgs = sum(len(fs) for _, _, fs in os.walk(name))
            print(f'[跳过] {name}/ 已存在 ({imgs} 张图)')
            print('\n[下一步] python prepare_lfw.py')
            return True
    return False


# ======== 方法1: HuggingFace datasets 库 ========

def try_huggingface():
    """通过 HuggingFace datasets 库下载 (支持国内镜像)"""
    if importlib.util.find_spec('datasets') is None:
        return False

    from datasets import load_dataset

    # 国内镜像优先
    for endpoint, label in [
        ('https://hf-mirror.com', 'HF 中国镜像'),
        ('https://huggingface.co', 'HF 官方'),
    ]:
        print(f'\n[尝试] {label} (datasets 库)...')
        os.environ['HF_ENDPOINT'] = endpoint
        try:
            print('  加载数据集 logasja/lfw ...')
            ds = load_dataset('logasja/lfw', split='train',
                              trust_remote_code=True)
            print(f'  共 {len(ds)} 条记录')
            _save_hf_dataset(ds)
            return True
        except Exception as e:
            print(f'  失败: {e}')

    return False


def _save_hf_dataset(ds):
    """将 HuggingFace dataset 对象保存为目录结构"""
    from PIL import Image as PILImage

    print('  保存图片到 lfw-deepfunneled/ ...')
    saved = 0
    errors = 0

    for row in ds:
        label = row.get('label') or row.get('name') or row.get('person', 'unknown')
        # 清理目录名: 去掉非法字符
        label = str(label).replace('/', '_').replace('\\', '_').strip()

        img_data = row.get('image') or row.get('img') or row.get('pixel_values')
        if img_data is None:
            errors += 1
            continue

        out_dir = os.path.join(LFW_EXTRACT_NAME, label)
        os.makedirs(out_dir, exist_ok=True)
        n = len(os.listdir(out_dir))
        out_path = os.path.join(out_dir, f'{n+1:04d}.jpg')

        try:
            if isinstance(img_data, PILImage.Image):
                img_data.save(out_path)
            else:
                PILImage.fromarray(img_data).save(out_path)
            saved += 1
        except Exception:
            errors += 1

        if saved % 1000 == 0:
            print(f'\r  已保存: {saved} 张', end='', flush=True)

    print(f'\n  完成: {saved} 张图片, {errors} 个错误')


# ======== 方法2: 直接 HTTP 下载 ========

def try_direct_download():
    """直接从 HTTP 下载 .tgz 文件"""
    for src in DIRECT_SOURCES:
        dst = src['dst']
        if os.path.exists(dst) and os.path.getsize(dst) > src['min_mb'] * 1024 * 1024:
            print(f'[跳过下载] {dst} 已存在')
            _extract_tgz(dst)
            return True

        print(f'\n[尝试] {src["name"]}')
        print(f'  URL: {src["url"]}')
        try:
            req = urllib.request.Request(
                src['url'], headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get('Content-Length', 0))
                if total:
                    print(f'  大小: {total/1024/1024:.0f} MB')
                downloaded = 0
                with open(dst, 'wb') as f:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            bar = '#' * int(pct / 2)
                            print(f'\r  [{bar:<50}] {pct:.1f}%', end='', flush=True)
                        else:
                            print(f'\r  {downloaded/1024/1024:.0f}MB', end='', flush=True)
            print()

            if os.path.getsize(dst) > src['min_mb'] * 1024 * 1024:
                print(f'  [OK] 下载完成')
                _extract_tgz(dst)
                return True
            else:
                print(f'  [!] 文件过小, 跳过')
                os.remove(dst)

        except Exception as e:
            print(f'\n  [FAIL] {e}')
            if os.path.exists(dst):
                os.remove(dst)

    return False


def _extract_tgz(tgz_path):
    print(f'\n[解压] {tgz_path} ...')
    with tarfile.open(tgz_path, 'r:gz') as tar:
        members = tar.getmembers()
        for i, m in enumerate(members):
            tar.extract(m, '.')
            if (i + 1) % 2000 == 0:
                print(f'\r  {i+1}/{len(members)}', end='', flush=True)
    print(f'\n[解压完成]')


# ======== 主函数 ========

def main():
    print('=' * 55)
    print('  LFW 人脸数据集 下载工具')
    print('  Labeled Faces in the Wild')
    print('=' * 55)

    if check_existing():
        return

    # 检查已有 tgz
    for name in LFW_TGZ_NAMES:
        if os.path.exists(name) and os.path.getsize(name) > 80 * 1024 * 1024:
            print(f'[发现] 已有压缩包: {name}')
            _extract_tgz(name)
            print('\n[下一步] python prepare_lfw.py')
            return

    # 方法1: HuggingFace
    if try_huggingface():
        print('\n[下一步] python prepare_lfw.py')
        return

    # 方法2: 直接下载
    if try_direct_download():
        print('\n[下一步] python prepare_lfw.py')
        return

    # 全部失败 → 手动说明
    print('\n' + '='*55)
    print('  自动下载失败, 请手动下载:')
    print('='*55)
    print('''
方法A - 浏览器直接下载 (推荐国内):
  1. 打开: http://vis-www.cs.umass.edu/lfw/
  2. 下载 "All images as gzipped tar file"
     文件名: lfw.tgz (~173MB)
  3. 将 lfw.tgz 放到本目录:
     F:\\door_project\\reid_project\\lfw.tgz
  4. 重新运行: python download_lfw.py
     (会自动检测并解压)

方法B - 安装 datasets 库后用 HF 镜像:
  pip install datasets
  python download_lfw.py

方法C - Kaggle (需要账号):
  https://www.kaggle.com/datasets/jessicali9530/lfw-dataset
  下载后解压, 将 lfw/ 目录放到本目录
''')


if __name__ == '__main__':
    main()
