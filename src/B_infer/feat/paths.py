# -*- coding: utf-8 -*-
"""B3（feat 組）路徑：全部由 config.py 衍生。"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'common'))
sys.path.insert(0, os.path.join(HERE, 'ext'))
import lib  # noqa: E402
C = lib.C

REGEN = C.cache_dir('regen')                       # out\B_regen_cache
WORK = os.path.join(C.OUT, 'B_work', 'feat')       # 中間產物
WEIGHTS = os.path.join(C.WEIGHTS, 'feat')
LUT = os.path.join(C.F_ASSET, 'codex_rh7_frozen_lut.npz')          # 測試偽彩色調色盤（target_curve）
OFFT42_REF = os.path.join(C.F_ASSET, 'official_offT_rgb42_cache.npz')  # 原 42 維特徵快取（只供比對）
PFULL_RAW_REF = os.path.join(C.F_ASSET, 'P_full_test_eo_raw.pkl')     # 原 P_full 原始推論（只供比對）
P_FULL_W = os.path.join(WEIGHTS, 'P_full_best.pt')
A2_W = [os.path.join(WEIGHTS, f'A2_seed{s}.pt') for s in (0, 1, 2)]
TRAIN_IR_IMG = os.path.join(C.DATA, 'train', 'IR', 'image')
TRAIN_IR_LBL = os.path.join(C.DATA, 'train', 'IR', 'label')
TRAIN_GROUPS = os.path.join(C.DATA, 'train_groups.csv')
K0_PKL = os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl')       # 只取鍵（200 張偽彩色測試圖）
V87F = os.path.join(C.F_SUBS, 'v87f.json')
V139A = os.path.join(C.F_SUBS, 'v139a.json')
for d in (REGEN, WORK):
    os.makedirs(d, exist_ok=True)


def k0_and_mods87():
    import pickle
    k0 = sorted(pickle.load(open(K0_PKL, 'rb')))
    v87 = lib.load_json(V87F)
    return k0, {k: [o for o in v87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in k0}


def peak_rss_mb():
    try:
        import psutil
        p = psutil.Process()
        return round(p.memory_info().peak_wset / 2**20, 1)   # Windows：峰值工作集
    except Exception:
        return None
