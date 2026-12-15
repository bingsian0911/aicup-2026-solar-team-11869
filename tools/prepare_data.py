# -*- coding: utf-8 -*-
"""把官方比賽資料 zip 解壓成本套件使用的 data\ 結構（只讀 zip，不改原檔）。
用法：python tools\prepare_data.py <官方資料資料夾>
  <官方資料資料夾> 內需有：
    第 1 階段資料\9_16_train_set.zip
    第 2 階段資料\9_30_test_set.zip
    第 2 階段資料\SolarDefectDataset_supplement.zip   （train_groups.csv）
    第 2 階段資料\evaluation_kit.zip                   （make_submission.py、test_images.csv）
產出：
  data\train\{EO,IR}\{image,label}\...    data\test\{EO,IR}\image\...
  data\train_groups.csv   data\test_images.csv
  data\evalkit\make_submission.py         data\evalkit\test_images.csv
"""
import os, sys, zipfile, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import config as C


def extract(zp, strip, dst, only=None):
    n = 0
    with zipfile.ZipFile(zp) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.endswith('/'):
                continue
            if not name.startswith(strip):
                continue
            rel = name[len(strip):]
            if only and not any(rel.startswith(o) for o in only):
                continue
            out = os.path.join(dst, *rel.split('/'))
            if os.path.exists(out) and os.path.getsize(out) == info.file_size:
                n += 1
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(info) as src, open(out, 'wb') as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else C.OFFICIAL_ZIP_DIR
    D = C.DATA
    os.makedirs(D, exist_ok=True)
    print('train', extract(os.path.join(src, '第 1 階段資料', '9_16_train_set.zip'), '9_16_train_set/', D, only=['train/']))
    print('test ', extract(os.path.join(src, '第 2 階段資料', '9_30_test_set.zip'), '9_30_test_set/', D, only=['test/']))
    print('suppl', extract(os.path.join(src, '第 2 階段資料', 'SolarDefectDataset_supplement.zip'), 'SolarDefectDataset_supplement/', D, only=['train_groups.csv']))
    ek = os.path.join(D, 'evalkit')
    print('evalkit', extract(os.path.join(src, '第 2 階段資料', 'evaluation_kit.zip'), 'author-kit_1012/', ek))
    shutil.copyfile(os.path.join(ek, 'test_images.csv'), os.path.join(D, 'test_images.csv'))
    for sub in ('train/EO/image', 'train/EO/label', 'train/IR/image', 'train/IR/label', 'test/EO/image', 'test/IR/image'):
        print(sub, len(os.listdir(os.path.join(D, *sub.split('/')))))


if __name__ == '__main__':
    main()
