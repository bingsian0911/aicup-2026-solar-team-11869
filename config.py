# -*- coding: utf-8 -*-
"""全套件唯一的路徑設定。所有程式只從這裡取路徑；搬到別台機器只需改這個檔（或設環境變數）。"""
import os

PKG = os.path.dirname(os.path.abspath(__file__))

# 官方資料（由 tools\prepare_data.py 從官方 zip 解出）
DATA = os.environ.get('V151A_DATA', os.path.join(PKG, 'data'))
TEST_IMAGES_CSV = os.path.join(DATA, 'test_images.csv')
EVALKIT = os.path.join(DATA, 'evalkit')
MAKE_SUBMISSION = os.path.join(EVALKIT, 'make_submission.py')
# 官方 zip 所在資料夾（只供 prepare_data.py 使用）
OFFICIAL_ZIP_DIR = os.environ.get('V151A_OFFICIAL_ZIPS', os.path.abspath(os.path.join(PKG, '..', '..', '01_官方比賽資料')))

FROZEN = os.path.join(PKG, 'frozen')          # 無法以程式重生的凍結資產與快取
WEIGHTS = os.path.join(PKG, 'weights')        # 推論用權重
OUT = os.environ.get('V151A_OUT', os.path.join(PKG, 'out'))  # 所有輸出
LOGS = os.path.join(PKG, 'logs')

# 凍結快取子資料夾
F_SUBS = os.path.join(FROZEN, 'submissions')      # v139a（鏈起點）與 v87f（模組格）
F_CACHE = os.path.join(FROZEN, 'cache')            # 測試端模型分數快取（凍結版）
F_ASSET = os.path.join(FROZEN, 'assets')           # 其他凍結資產（場景群、鍵清單…）

HF_HOME = os.path.join(WEIGHTS, 'hf')              # bert-base-chinese 等 HuggingFace 模型（離線）
os.environ['HF_HOME'] = HF_HOME                    # 一律用套件內的模型檔，不連網
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('PYTHONUTF8', '1')

UPLOADED_SHA256 = {
    'v139a': '83623DE6536BF9D89D527A4A60EDB6A01FA40514F957E8D18EBEEC39199C4CDC',
    'v140a': 'C1E1E687AA485D2B9D0345161EA4BBF7CDC8582FAC6003229C9A2CD4A3D0E2F0',
}


def cache_dir(mode):
    """mode='frozen'：用凍結快取；mode='regen'：用 B 步驟由權重重新推論的快取。"""
    if mode == 'frozen':
        return F_CACHE
    if mode == 'regen':
        return os.path.join(OUT, 'B_regen_cache')
    raise ValueError(mode)
