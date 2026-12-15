# -*- coding: utf-8 -*-
r"""官方物理 LR（GRAND-8 的 z_off）沒有存檔的權重：每次跑規則鏈時由 s5_v150ab.official_lr_score 現場重訓
（StandardScaler＋LogisticRegression(C=0.2, class_weight='balanced', max_iter=500)，官方 G01–G04 的 18 維物理特徵，
標籤 gray_b5_w5.npz 的 tr_y／tr_g）。本程式驗證：(1) 同輸入連跑兩次決策值逐元素相同；(2) 用重生的 official_phys_cache 與用凍結版結果相同。"""
import os, sys, json, time
import numpy as np
import paths
import lib
sys.path.insert(0, os.path.join(paths.HERE, '..', '..', 'A_chain'))
import s5_v150ab as S5  # noqa: E402


def run():
    t0 = time.time()
    fz = lib.Cache('frozen')
    gd = np.load(fz('gray_b5_w5.npz'), allow_pickle=True)
    a = S5.official_lr_score(fz, gd)
    b = S5.official_lr_score(fz, gd)
    rg = lib.Cache('regen')
    c = S5.official_lr_score(rg, gd) if os.path.exists(os.path.join(paths.REGEN, 'official_phys_cache.npz')) else None
    m = dict(name='official_lr_determinism', n=int(a.size), run1_vs_run2_identical=bool(np.array_equal(a, b)),
             run1_vs_run2_max_abs=float(np.abs(a - b).max()),
             frozen_vs_regen_features_identical=None if c is None else bool(np.array_equal(a, c)),
             frozen_vs_regen_max_abs=None if c is None else float(np.abs(a - c).max()),
             regen_cache_used=rg.used, seconds=round(time.time() - t0, 2))
    print('[lr]', m, flush=True)
    return m


if __name__ == '__main__':
    run()
