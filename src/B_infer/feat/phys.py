# -*- coding: utf-8 -*-
r"""逐字取自原程式（只改路徑）：
  extract_1ch_official_phys   ← 05_實驗\cmd85\R20_OFFICIAL_RELABEL\step1_official_teacher.py
  Palette / palette('target') ← 05_實驗\cmd85\W4\w4lib.py（LUT＝codex_rh7 frozen_lut.npz，SHA D312112B…）
  extract_rgb_wh_36           ← 05_實驗\cmd85\R20_OFFICIAL_RELABEL\train_official_rgb_wh_teacher_logo4.py
  render_with_curve / load_target_curve ← 05_實驗\cmd85\R20_OFFICIAL_RELABEL\build_official_pseudogen_yolo.py"""
import numpy as np
import cv2
from scipy.spatial import cKDTree
import paths
from lib import quad4

FEAT_NAMES = [
    'p99_p50', 'max_p50', 'p95_p50', 'hp3_max', 'hp7_max',
    'depth', 'hotFrac25', 'hotFrac40', 'satFrac', 'p99_m_ratio',
    'm_vs_nbM', 'p99_vs_nbM', 'p99_vs_nb99', 'max_vs_nb99',
    'p99_imgZ', 'm_imgZ', 'p99_rank_img', 'n_nbr_norm'
]


def extract_1ch_official_phys(im_u8, quads):
    g = im_u8.astype(np.float32)
    H, W = g.shape[:2]
    n = len(quads)
    if n == 0:
        return np.zeros((0, len(FEAT_NAMES)), np.float32)
    nz = g[g > 5]
    g_med = float(np.median(nz)) if len(nz) else 128.0
    g_mad = float(np.median(np.abs(nz - g_med))) + 2.0 if len(nz) else 20.0
    hp3 = g - cv2.GaussianBlur(g, (0, 0), 3.0)
    hp7 = g - cv2.GaussianBlur(g, (0, 0), 7.0)

    q_arr = np.stack([quad4(q) for q in quads])
    centers = q_arr.mean(1)
    sides = np.array([max(np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[2]-q[1]), 1.0) for q in q_arr])
    dmat = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    nbr_mask = dmat < 1.55 * sides[:, None]
    np.fill_diagonal(nbr_mask, False)

    means = np.full(n, g_med, np.float32)
    p99s = np.full(n, g_med, np.float32)
    items = []
    for i, q in enumerate(q_arr):
        qq = np.rint(q).astype(np.int32)
        x0, y0 = max(0, int(qq[:, 0].min())), max(0, int(qq[:, 1].min()))
        x1, y1 = min(W, int(qq[:, 0].max())+1), min(H, int(qq[:, 1].max())+1)
        if x1 <= x0 or y1 <= y0:
            items.append(None); continue
        m = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(m, [qq - np.array([x0, y0], np.int32)], 1)
        mb = m > 0
        if not mb.any():
            items.append(None); continue
        vg = g[y0:y1, x0:x1][mb]
        means[i] = float(vg.mean())
        p99s[i] = float(np.percentile(vg, 99))
        items.append((x0, y0, x1, y1, mb))

    ord_ = np.argsort(p99s)
    ranks = np.empty(n, np.float32)
    ranks[ord_] = np.linspace(0.0, 1.0, n, dtype=np.float32) if n > 1 else [1.0]

    out = np.zeros((n, len(FEAT_NAMES)), np.float32)
    scale = 1.4826 * g_mad
    for i, it in enumerate(items):
        if it is None: continue
        x0, y0, x1, y1, mb = it
        vg = g[y0:y1, x0:x1][mb]
        vh3 = hp3[y0:y1, x0:x1][mb]; vh7 = hp7[y0:y1, x0:x1][mb]
        p50 = float(np.median(vg)); p95 = float(np.percentile(vg, 95))
        p99 = p99s[i]; mx = float(vg.max())
        sub = g[y0:y1, x0:x1].copy(); sub[~mb] = -1
        py, px = np.unravel_index(np.argmax(sub), sub.shape)
        dt = cv2.distanceTransform(mb.astype(np.uint8), cv2.DIST_L2, 3)
        depth = float(dt[py, px]) / (float(dt.max()) + 1e-3)
        hot25 = float((vg > p50 + 25.0).mean())
        hot40 = float((vg > p50 + 40.0).mean())
        sat = float((vg >= 245.0).mean())
        nb = np.flatnonzero(nbr_mask[i])
        nb_m = float(np.median(means[nb])) if len(nb) else g_med
        nb_99 = float(np.median(p99s[nb])) if len(nb) else float(np.median(p99s))
        out[i] = [
            (p99 - p50) / scale, (mx - p50) / scale, (p95 - p50) / scale,
            float(vh3.max()) / scale, float(vh7.max()) / scale,
            depth, hot25, hot40, sat, (p99 - p50) / (mx - p50 + 1.0),
            (means[i] - nb_m) / scale, (p99 - nb_m) / scale, (p99 - nb_99) / scale, (mx - nb_99) / scale,
            (p99 - g_med) / scale, (means[i] - g_med) / scale, ranks[i], min(len(nb), 8) / 8.0
        ]
    return out


# ---- w4lib：調色盤反解溫度索引 T ----
def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


class Palette:
    def __init__(self, curve, T):
        self.curve = np.asarray(curve, np.float64)
        self.T = np.asarray(T, np.float64)
        self.tree = cKDTree(self.curve)

    def query(self, bgr):
        flat = bgr.reshape(-1, 3).astype(np.float64)
        d, j = self.tree.query(flat, workers=1)
        return self.T[j].reshape(bgr.shape[:2]), d.reshape(bgr.shape[:2])

    def to_T8(self, bgr):
        if not is_color(bgr):
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        t, _ = self.query(bgr)
        t8 = np.maximum(np.round(t * 255), 9).astype(np.uint8)
        t8[bgr.max(2) <= 12] = 0
        return cv2.merge([t8, t8, t8])


_P = {}


def palette_target():
    if 'target' not in _P:
        z = np.load(paths.LUT)
        _P['target'] = Palette(z['target_curve'], np.linspace(0, 1, 1024))
    return _P['target']


# ---- build_official_pseudogen_yolo：offT 渲染 ----
def load_target_curve():
    z = np.load(paths.LUT)
    return np.clip(np.rint(z['target_curve']), 0, 255).astype(np.uint8)


def render_with_curve(gray, curve, lo_pct=1.0, hi_pct=99.6, gamma=1.0, shift=0.0):
    nz = gray > 5
    out = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    if not nz.any():
        return out
    vals = gray[nz].astype(np.float32)
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    if hi <= lo + 2.0:
        hi = lo + 20.0
    u = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        u = np.power(u, gamma)
    u = np.clip(u + shift, 0.0, 1.0)
    idx = np.clip(np.rint(u * (len(curve) - 1)).astype(np.int32), 0, len(curve) - 1)
    out[nz] = curve[idx]
    return out


# ---- train_official_rgb_wh_teacher_logo4：42 維 ----
def extract_rgb_wh_36(bgr, quads):
    B = bgr[:, :, 0]
    G = bgr[:, :, 1]
    R = bgr[:, :, 2]
    WH = np.minimum(np.minimum(R, G), B)
    f_wh = extract_1ch_official_phys(WH, quads)
    f_b = extract_1ch_official_phys(B, quads)
    n = len(quads)
    if n == 0:
        return np.zeros((0, 42), np.float32)
    q_arr = np.stack([quad4(q) for q in quads])
    H, W = B.shape
    Bf = B.astype(np.float32); WHf = WH.astype(np.float32); Gf = G.astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Sat = hsv[:, :, 1].astype(np.float32)

    centers = q_arr.mean(1)
    sides = np.array([max(np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[2]-q[1]), 1.0) for q in q_arr])
    dmat = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    nbr_mask = dmat < 1.55 * sides[:, None]; np.fill_diagonal(nbr_mask, False)

    bp99 = np.zeros(n, np.float32); whp99 = np.zeros(n, np.float32)
    ibp99 = np.zeros(n, np.float32); minsat = np.zeros(n, np.float32)
    for i, q in enumerate(q_arr):
        qq = np.rint(q).astype(np.int32)
        x0, y0 = max(0, int(qq[:, 0].min())), max(0, int(qq[:, 1].min()))
        x1, y1 = min(W, int(qq[:, 0].max())+1), min(H, int(qq[:, 1].max())+1)
        if x1 <= x0 or y1 <= y0: continue
        m = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(m, [qq - np.array([x0, y0], np.int32)], 1)
        mb = m > 0
        if not mb.any(): continue
        vb = Bf[y0:y1, x0:x1][mb]; vw = WHf[y0:y1, x0:x1][mb]; vg = Gf[y0:y1, x0:x1][mb]; vs = Sat[y0:y1, x0:x1][mb]
        bp99[i] = np.percentile(vb, 99); whp99[i] = np.percentile(vw, 99)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        im = dt >= max(2.0, 0.25 * dt.max())
        ibp99[i] = np.percentile(Bf[y0:y1, x0:x1][im], 99) if im.any() else bp99[i]
        hm = vg >= np.percentile(vg, 95)
        minsat[i] = vs[hm].min() if hm.any() else 255.0

    extra = np.zeros((n, 6), np.float32)
    for i in range(n):
        nb = np.flatnonzero(nbr_mask[i])
        if len(nb) == 0: nb = np.arange(n)
        nb_b = np.median(bp99[nb]); nb_bmad = np.median(np.abs(bp99[nb] - nb_b)) + 5.0
        nb_w = np.median(whp99[nb]); nb_wmad = np.median(np.abs(whp99[nb] - nb_w)) + 5.0
        extra[i] = [
            (bp99[i] - nb_b) / 50.0,
            (bp99[i] - nb_b) / nb_bmad,
            (whp99[i] - nb_w) / 50.0,
            (whp99[i] - nb_w) / nb_wmad,
            (ibp99[i] - np.median(ibp99[nb])) / 50.0,
            (255.0 - minsat[i]) / 255.0,
        ]
    return np.concatenate([f_wh, f_b, extra], axis=1)
