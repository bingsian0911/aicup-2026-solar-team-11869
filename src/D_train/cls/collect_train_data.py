# -*- coding: utf-8 -*-
r"""（打包用，一次性）複製模組分類器群的訓練輸入進套件（只讀歸檔）：
  frozen\vlm_labels\  ：Gemini 代理目視評級（1,558）與據此建出的 train_meta_official_v3_vlm.pkl、5 支 save_vlm_*.py、視覺裁判輸出
  train_data\w5_img\{G,T}\：W5 外部訓練影像（India Plot_16/17、PV-HSD o_/d_；由 05_實驗\cmd85\W5\s1_build.py 建）7,716 張 G 與 T
  train_data\w5_train_meta.pkl：W5／R13 基礎訓練標註（W5\cache\train_meta.pkl）"""
import os, sys, csv, shutil, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, PKG); sys.path.insert(0, os.path.join(PKG, 'src', 'common'))
import config as C  # noqa: E402
import lib  # noqa: E402

ARC = os.path.abspath(os.path.join(PKG, '..', '..'))
R20 = os.path.join(ARC, '05_實驗', 'cmd85', 'R20_OFFICIAL_RELABEL')
W5C = os.path.join(ARC, '05_實驗', 'cmd85', 'W5', 'cache')
VL = os.path.join(C.FROZEN, 'vlm_labels')
TD = os.path.join(PKG, 'train_data')

VLM_FILES = ['train_meta_official_v3_vlm.pkl', 'save_vlm_300.py', 'save_vlm_india_598.py', 'save_vlm_round2_1198.py',
             'save_vlm_final_1258.py', 'save_vlm_1558_and_build_v3.py', 'vlm_gold_898.json', 'vlm_gold_1198.json',
             'vlm_gold_1258_verified.json', 'vlm_gold_1558_final.json', 'vlm_visual_judge_9277.pkl']


def main():
    os.makedirs(VL, exist_ok=True)
    rows = []
    for fn in VLM_FILES:
        s, d = os.path.join(R20, fn), os.path.join(VL, fn)
        if not os.path.exists(d):
            shutil.copy2(s, d)
        rows.append(dict(frozen='vlm_labels/' + fn, bytes=os.path.getsize(d), sha256=lib.sha256(d), source=os.path.relpath(s, ARC),
                         note='Gemini 代理目視評級外部訓練資料（非測試）；評級寫死在 save_vlm_*.py，無法以程式重生'))
    # README.txt 由人手寫在 frozen\vlm_labels\（不在此覆寫）
    tm = pickle.load(open(os.path.join(R20, 'train_meta_official_v3_vlm.pkl'), 'rb'))
    keys = sorted({i['key'] for i in tm})
    n = 0
    for arm in ('G', 'T'):
        od = os.path.join(TD, 'w5_img', arm); os.makedirs(od, exist_ok=True)
        for k in keys:
            s, d = os.path.join(W5C, 'img', arm, k + '.png'), os.path.join(od, k + '.png')
            if not os.path.exists(d):
                shutil.copy2(s, d)
            n += 1
    shutil.copy2(os.path.join(W5C, 'train_meta.pkl'), os.path.join(TD, 'w5_train_meta.pkl'))
    rows.append(dict(frozen='../train_data/w5_img/{G,T}/*.png', bytes=sum(os.path.getsize(os.path.join(TD, 'w5_img', a, k + '.png')) for a in 'GT' for k in keys),
                     sha256='(逐檔，見 checksums\\train_data_w5_img.csv)', source='05_實驗\\cmd85\\W5\\cache\\img\\{G,T}', note=f'{n} 個 PNG（7,716 鍵 × G/T）；由 W5\\s1_build.py 從外部資料建出'))
    rows.append(dict(frozen='../train_data/w5_train_meta.pkl', bytes=os.path.getsize(os.path.join(TD, 'w5_train_meta.pkl')),
                     sha256=lib.sha256(os.path.join(TD, 'w5_train_meta.pkl')), source='05_實驗\\cmd85\\W5\\cache\\train_meta.pkl', note='W5／R13 基礎訓練標註'))
    with open(os.path.join(PKG, 'checksums', 'train_data_w5_img.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(['file', 'bytes', 'sha256'])
        for a in 'GT':
            for k in keys:
                p = os.path.join(TD, 'w5_img', a, k + '.png'); w.writerow([f'train_data/w5_img/{a}/{k}.png', os.path.getsize(p), lib.sha256(p)])
    with open(os.path.join(PKG, 'checksums', 'frozen_sources_vlm_labels.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('done', n)


if __name__ == '__main__':
    main()
