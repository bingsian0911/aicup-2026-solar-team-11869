# -*- coding: utf-8 -*-
"""B 步驟（模組分類器群：W5、R13、VLM3、R21）專用路徑。全部由 config.py 衍生。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'src', 'common'))
import config as C  # noqa: E402

W = os.path.join(C.WEIGHTS, 'cls')
REGEN = C.cache_dir('regen')
WORK = os.path.join(C.OUT, 'B_work', 'cls')
LUT = os.path.join(C.F_ASSET, 'frozen_lut.npz')      # codex_rh7 frozen_lut（target_curve：T 臂色盤反解）
LUT_SHA = 'd312112b979fc6468c4fd1e32b485d149612eb3299d5aa795d7a5e41d938366a'
K0_PKL = os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl')   # 鍵＝200 張偽彩色測試影像
V87F = os.path.join(C.F_SUBS, 'v87f.json')                      # 偽彩色模組格
# 灰階 IR 物件清單：v145b 的灰階 IR panel/hotspot 物件（A 鏈重建輸出，與上傳 v145b 逐位元相同）
V145B = os.environ.get('V151A_V145B', os.path.join(C.OUT, 'A_frozen', 'v145b.json'))


def w5(arm, seed):
    return os.path.join(W, f'w5_{arm}_s{seed}.pt')


def r13(arch, arm):
    return os.path.join(W, f'r13_{arch}_{arm}_s0.pt')


def vlm3(arch, arm):
    return os.path.join(W, f'vlm3_{arch}_{arm}_s0.pt')


def r21(arch, arm='G'):
    return os.path.join(W, f'r21_{arch}_{arm}_offvlm.pt')
