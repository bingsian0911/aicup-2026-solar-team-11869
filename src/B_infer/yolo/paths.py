# -*- coding: utf-8 -*-
r"""B 步驟 YOLO 偵測族群的路徑（全部由 config.py 衍生）。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', 'common')))
import lib  # noqa: E402
C = lib.C

W = os.path.join(C.WEIGHTS, 'yolo')
B5_WEIGHTS = {   # 名稱 → 權重（B5 臂 1 五種子，YOLO11s-OBB）
    'arm1': os.path.join(W, 'b5_arm1_seed0_last.pt'),
    'seed1': os.path.join(W, 'b5_seed1_last.pt'),
    'seed2': os.path.join(W, 'b5_seed2_last.pt'),
    'seed3': os.path.join(W, 'b5_seed3_last.pt'),
    'seed4': os.path.join(W, 'b5_seed4_last.pt'),
}
EXT_HSD = os.path.join(W, 'ext_hsd_best.pt')
B5_VLM = os.path.join(W, 'b5_vlm_s0_last.pt')
W4M_VLM = os.path.join(W, 'w4m_vlm_s0_last.pt')
OFF_RGB = os.path.join(W, 'off_rgb_yolo11m_s0_last.pt')
YOLO11M_OBB_PRETRAINED = os.path.join(W, 'yolo11m-obb.pt')

FROZEN_LUT = os.path.join(C.F_ASSET, 'frozen_lut.npz')            # codex_rh7 調色盤 LUT（target_curve）
FROZEN_GRAY_SCAN = os.path.join(C.F_CACHE, 'gray_b5_w5.npz')       # 灰階 W5 欄位（非本族群）由此沿用
REGEN = C.cache_dir('regen')
WORK = os.path.join(C.OUT, 'B_work', 'yolo')
TRAIN_OUT = os.path.join(C.OUT, 'D_train')
TRAIN_DATA = os.path.join(C.PKG, 'train_data')
os.makedirs(REGEN, exist_ok=True); os.makedirs(WORK, exist_ok=True)


def test_pseudo_keys():
    """200 張偽彩色測試影像鍵（與鏈 A 相同來源：frozen\\cache\\b5_arm1_test_pseudo.pkl 的鍵排序）。"""
    import pickle
    return sorted(pickle.load(open(os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl'), 'rb')))


def v87f():
    return lib.load_json(os.path.join(C.F_SUBS, 'v87f.json'))


def v145b_path():
    """灰階測試模組格＝v145b 的灰階 IR panel／hotspot 物件。用鏈 A 重建的 v145b（與上傳檔逐位元相同）。"""
    for p in (os.path.join(C.OUT, 'A_frozen', 'v145b.json'),):
        if os.path.exists(p):
            return p
    raise FileNotFoundError('先執行 src\\A_chain\\run_chain.py（產生 out\\A_frozen\\v145b.json）')
