# -*- coding: utf-8 -*-
r"""C_raw（從原始資料重建 v139a）的路徑設定；全部由 P\config.py 推導。

三棵「舊版面樹」（相對路徑一律沿用舊工作區 AI-CUP\ 的版面：`上傳\...`、`work\...`）：
  TREE_CODE   = P\src\C_raw\tree        程式（舊腳本的副本；需改路徑的副本在 patches 清單內，見 C_raw_notes.md）
  TREE_FROZEN = P\frozen\C_raw          凍結輸入與比對用的上傳檔
  TREE_W      = P\weights\C_raw         權重
執行前 materialize.py 把三棵樹合成 ROOT（= P\out\C_raw\root，舊 AI-CUP 根目錄的鏡像），
再把 ROOT\work\baseline\aicup_pv_baseline\data 接到 P\data（junction）。

OpenCV 的 cv2.imread 不吃非 ASCII 路徑，而套件路徑含中文，所以另建一個 ASCII 別名（junction）指向 P：
  ALIAS = %LOCALAPPDATA%\aicup_c_raw_alias  → P （可用環境變數 C_RAW_ALIAS 改位置）
所有子程序都經由 ALIAS 存取 ROOT 與資料。別名只是捷徑，不存資料。"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_REAL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PKG_REAL)
import config  # noqa: E402

TREE_CODE = os.path.join(config.PKG, 'src', 'C_raw', 'tree')
TREE_FROZEN = os.path.join(config.FROZEN, 'C_raw')
TREE_W = os.path.join(config.WEIGHTS, 'C_raw')
OUT_REAL = os.path.join(config.OUT, 'C_raw')
LOGS_REAL = os.path.join(config.LOGS, 'C_raw')
CHECKSUMS = os.path.join(config.PKG, 'checksums')

# 只供 collect.py 使用（從封存讀取，唯讀）
ARCHIVE = os.environ.get('C_RAW_ARCHIVE', os.path.abspath(os.path.join(config.PKG, '..', '..')))
OLD2ARCH = {'上傳': '02_上傳紀錄', 'work': '05_實驗'}

ALIAS = os.environ.get('C_RAW_ALIAS', os.path.join(os.environ.get('LOCALAPPDATA') or os.environ.get('TEMP'), 'aicup_c_raw_alias'))


def via_alias(p):
    """把 P 底下的實際路徑換成經 ASCII 別名的路徑。"""
    rel = os.path.relpath(p, config.PKG)
    return os.path.join(ALIAS, rel)


ROOT = via_alias(os.path.join(OUT_REAL, 'root'))       # 舊 AI-CUP 根目錄鏡像（經別名）
OUT = via_alias(OUT_REAL)
DATA = via_alias(config.DATA)
PY = sys.executable


def old2arch(rel):
    top, _, rest = rel.replace('/', '\\').partition('\\')
    return os.path.join(ARCHIVE, OLD2ARCH[top], rest)


def ensure_alias():
    """建立（或確認）ASCII 別名 junction → P。"""
    import subprocess
    if os.path.exists(ALIAS):
        if os.path.samefile(os.path.join(ALIAS, 'config.py'), os.path.join(config.PKG, 'config.py')):
            return ALIAS
        raise SystemExit('別名已存在但不是指向本套件：' + ALIAS)
    os.makedirs(os.path.dirname(ALIAS), exist_ok=True)
    subprocess.run(['cmd', '/c', 'mklink', '/J', ALIAS, config.PKG], check=True, capture_output=True)
    return ALIAS
