# -*- coding: utf-8 -*-
r"""official_phys_cache.npz（X_tr、X_te_G、X_te_T）。原程式：05_實驗\cmd85\R20_OFFICIAL_RELABEL\step1_official_teacher.py 的特徵段
（proc_train／proc_test／ThreadPoolExecutor(12)）。改動：只改路徑；LOGO-4 評估與 12 層 Public 分層段落不在此（不影響快取）。
  X_tr：官方訓練 IR 全部 1,046 張（label 檔排序），每個 solar_panel／hotspot 標註框，灰階讀圖。
  X_te_G／X_te_T：200 張測試偽彩色（k0），v87f 模組格 16,378；G＝BT.601 灰階，T＝frozen_lut target_curve 反解溫度索引。
用法：python s1_official_phys.py [輸出路徑]"""
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import paths
import lib
from phys import extract_1ch_official_phys, palette_target, FEAT_NAMES


def proc_train(lf):
    ann = json.load(open(os.path.join(paths.TRAIN_IR_LBL, lf), encoding='utf-8'))
    stem = lf[:-5]
    shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
    if not shapes: return stem, np.zeros((0, len(FEAT_NAMES)), np.float32)
    g = lib.imread(os.path.join(paths.TRAIN_IR_IMG, f'{stem}.jpg'), cv2.IMREAD_GRAYSCALE)
    return stem, extract_1ch_official_phys(g, [s['points'] for s in shapes])


def proc_test(args):
    k, quads, pal = args
    bgr = lib.imread(os.path.join(lib.C.DATA, *k.split('/')), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t = pal.to_T8(bgr)[..., 0]
    return k, extract_1ch_official_phys(g, quads), extract_1ch_official_phys(t, quads)


def run(out=None):
    out = out or os.path.join(paths.REGEN, 'official_phys_cache.npz')
    t0 = time.time()
    lfs = sorted(f for f in os.listdir(paths.TRAIN_IR_LBL) if f.endswith('.json'))   # 與原 sorted(glob('*.json')) 同序
    k0, mods87 = paths.k0_and_mods87()
    pal = palette_target()
    with ThreadPoolExecutor(max_workers=12) as ex:
        r_tr = dict(ex.map(proc_train, lfs))
        r_te = list(ex.map(proc_test, [(k, [o['points'] for o in mods87[k]], pal) for k in k0]))
    X_tr = np.concatenate([r_tr[lf[:-5]] for lf in lfs], axis=0)
    X_te_G = np.concatenate([x[1] for x in r_te], axis=0)
    X_te_T = np.concatenate([x[2] for x in r_te], axis=0)
    np.savez_compressed(out, X_tr=X_tr, X_te_G=X_te_G, X_te_T=X_te_T)
    sec = time.time() - t0
    m = dict(name='official_phys_cache', seconds=round(sec, 1), n_train_images=len(lfs), n_test_images=len(k0),
             X_tr=list(X_tr.shape), X_te=list(X_te_G.shape), device='cpu (12 threads)', peak_rss_MB=paths.peak_rss_mb())
    print('[official_phys]', m, flush=True)
    return m


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else None)
