# -*- coding: utf-8 -*-
"""共用函式（逐字取自原程式：w5lib.quad4、s3_eval.score、build_v150/151 的 logit/zscore/load_tta3）。"""
import os, sys, json, hashlib, subprocess, time
import numpy as np
import cv2

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import config as C  # noqa: E402


# ---- 幾何（w5lib.quad4 / s3_eval.quad4 相同）----
def quad4(q):
    q = np.asarray(q, np.float32).reshape(-1, 2)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(q))
    c = q.mean(0)
    return q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))].astype(np.float32)


def r0_score(quads, det):
    """R0：偵測框中心落在模組四邊形內的 conf 加總（p46rh7\\s3_eval.score）。"""
    det = np.asarray(det, np.float32).reshape(-1, 6)
    S = np.zeros(len(quads))
    for m, q in enumerate(quads):
        q = quad4(q).reshape(-1, 1, 2)
        for x, y, c in det[:, [0, 1, 5]]:
            if cv2.pointPolygonTest(q, (float(x), float(y)), False) >= 0:
                S[m] += c
    return S


# ---- 分數轉換（build_v150_suite / build_v151_suite）----
def logit(p):
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def zscore(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def load_tta3(p):
    z = np.load(p)
    return (z['o'] + z['h'] + z['v']) / 3.0


# ---- 影像讀取（路徑含中文時 cv2.imread 會失敗，改用 imdecode；解碼器相同）----
def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


# ---- 檔案 ----
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest().upper()


def load_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def counts(sub):
    c = {'solar_panel': 0, 'hotspot': 0, 'crack': 0}
    for v in sub.values():
        for o in v:
            c[o['label']] += 1
    return c


class Cache:
    """依模式取快取：regen 模式下若 B 步驟已產生該檔就用新檔，否則退回凍結檔（並記錄）。"""

    def __init__(self, mode='frozen'):
        self.mode = mode
        self.used = {}
        # 可用環境變數 V151A_REGEN_EXCLUDE＝檔名,檔名… 讓 regen 模式指定某些檔仍用凍結版（逐項歸因用）
        self.exclude = {x for x in os.environ.get('V151A_REGEN_EXCLUDE', '').split(',') if x}

    def __call__(self, name):
        f = os.path.join(C.F_CACHE, name)
        if self.mode == 'regen' and name not in self.exclude:
            r = os.path.join(C.cache_dir('regen'), name)
            if os.path.exists(r):
                self.used[name] = 'regen'
                return r
        self.used[name] = 'frozen'
        return f


def asset(name):
    return os.path.join(C.F_ASSET, name)


def official_check(path, with_csv=True):
    """執行官方 make_submission.py --check；回傳 (returncode, stdout+stderr)。"""
    cmd = [sys.executable, C.MAKE_SUBMISSION, '--check', path]
    if with_csv:
        cmd += ['--test-images', C.TEST_IMAGES_CSV]
    env = dict(os.environ, PYTHONUTF8='1')
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', env=env)
    return r.returncode, (r.stdout or '') + (r.stderr or '')


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.sec = time.time() - self.t
        print(f'[time] {self.name}: {self.sec:.1f} s', flush=True)
