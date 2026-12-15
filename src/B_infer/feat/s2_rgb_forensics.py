# -*- coding: utf-8 -*-
r"""test_pseudo_rgb_feats.npz（22 維原始 RGB 特徵，X[:,3]＝B_p99_vs_nbr＝Bp99）。
原程式：05_實驗\cmd85\R20_OFFICIAL_RELABEL\extract_rgb_color_forensics.py 的特徵段（逐字）。
改動：只改路徑；cv2.imread 改 lib.imread（同解碼器）；12 層 Public 分層相關性報表段落不在此（不影響快取）。
用法：python s2_rgb_forensics.py [輸出路徑]"""
import os, sys, time
import numpy as np
import cv2
import paths
import lib
from lib import quad4

feat_names = [
    "B_p99", "B_max", "B_p99_vs_p50", "B_p99_vs_nbr", "B_mean_vs_nbr",
    "G_p99", "G_p99_vs_p50", "G_p99_vs_nbr", "G_mean_vs_nbr",
    "R_p99", "R_mean_vs_nbr",
    "Wh_frac200", "Wh_frac160", "Yel_frac", "MinSat_hot",
    "B_hp3_max", "G_hp3_max", "B_p99_rank", "G_p99_rank",
    "Edge_B_p99", "Int_B_p99", "Int_vs_Edge_B",
]


def run(out=None):
    out = out or os.path.join(paths.REGEN, 'test_pseudo_rgb_feats.npz')
    t0 = time.time()
    k0, mods87 = paths.k0_and_mods87()
    feats = []
    for k in k0:
        im = lib.imread(os.path.join(lib.C.DATA, *k.split('/')))  # BGR
        B = im[:, :, 0].astype(np.float32)
        G = im[:, :, 1].astype(np.float32)
        R = im[:, :, 2].astype(np.float32)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        Sat = hsv[:, :, 1].astype(np.float32)
        B_hp3 = B - cv2.GaussianBlur(B, (0, 0), 3.0)
        G_hp3 = G - cv2.GaussianBlur(G, (0, 0), 3.0)
        H, W = B.shape

        q_arr = np.stack([quad4(o['points']) for o in mods87[k]])
        n = len(q_arr)
        centers = q_arr.mean(1)
        sides = np.array([max(np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[2]-q[1]), 1.0) for q in q_arr])
        dmat = np.linalg.norm(centers[:, None] - centers[None], axis=2)
        nbr_mask = dmat < 1.55 * sides[:, None]
        np.fill_diagonal(nbr_mask, False)

        Bp99 = np.zeros(n); Bmean = np.zeros(n); Gp99 = np.zeros(n); Gmean = np.zeros(n); Rmean = np.zeros(n)
        items = []
        for i, q in enumerate(q_arr):
            qq = np.rint(q).astype(np.int32)
            x0, y0 = max(0, int(qq[:, 0].min())), max(0, int(qq[:, 1].min()))
            x1, y1 = min(W, int(qq[:, 0].max())+1), min(H, int(qq[:, 1].max())+1)
            m = np.zeros((y1-y0, x1-x0), np.uint8)
            cv2.fillPoly(m, [qq - np.array([x0, y0], np.int32)], 1)
            mb = m > 0
            vb = B[y0:y1, x0:x1][mb]; vg = G[y0:y1, x0:x1][mb]; vr = R[y0:y1, x0:x1][mb]
            Bp99[i] = np.percentile(vb, 99); Bmean[i] = vb.mean()
            Gp99[i] = np.percentile(vg, 99); Gmean[i] = vg.mean()
            Rmean[i] = vr.mean()
            items.append((x0, y0, x1, y1, mb, m))

        Brank = np.argsort(np.argsort(Bp99)) / max(1, n-1)
        Grank = np.argsort(np.argsort(Gp99)) / max(1, n-1)

        img_f = np.zeros((n, len(feat_names)), np.float32)
        for i, (x0, y0, x1, y1, mb, m) in enumerate(items):
            vb = B[y0:y1, x0:x1][mb]; vg = G[y0:y1, x0:x1][mb]; vr = R[y0:y1, x0:x1][mb]; vs = Sat[y0:y1, x0:x1][mb]
            vbhp = B_hp3[y0:y1, x0:x1][mb]; vghp = G_hp3[y0:y1, x0:x1][mb]
            nb = np.flatnonzero(nbr_mask[i])
            nb_Bp99 = np.median(Bp99[nb]) if len(nb) else np.median(Bp99)
            nb_Bm = np.median(Bmean[nb]) if len(nb) else np.median(Bmean)
            nb_Gp99 = np.median(Gp99[nb]) if len(nb) else np.median(Gp99)
            nb_Gm = np.median(Gmean[nb]) if len(nb) else np.median(Gmean)
            nb_Rm = np.median(Rmean[nb]) if len(nb) else np.median(Rmean)
            dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
            int_m = dt >= max(2.0, 0.25 * dt.max())
            edg_m = mb & ~int_m
            int_b = np.percentile(B[y0:y1, x0:x1][int_m], 99) if int_m.any() else Bp99[i]
            edg_b = np.percentile(B[y0:y1, x0:x1][edg_m], 99) if edg_m.any() else Bp99[i]
            hot_m = vg >= np.percentile(vg, 95)
            min_sat_hot = vs[hot_m].min() if hot_m.any() else 255.0
            img_f[i] = [
                Bp99[i], vb.max(), Bp99[i] - np.median(vb), Bp99[i] - nb_Bp99, Bmean[i] - nb_Bm,
                Gp99[i], Gp99[i] - np.median(vg), Gp99[i] - nb_Gp99, Gmean[i] - nb_Gm,
                np.percentile(vr, 99), Rmean[i] - nb_Rm,
                ((vb > 200) & (vg > 200) & (vr > 200)).mean(),
                ((vb > 160) & (vg > 200) & (vr > 220)).mean(),
                ((vg > 210) & (vr > 230)).mean(),
                min_sat_hot,
                vbhp.max(), vghp.max(), Brank[i], Grank[i],
                edg_b, int_b, int_b - edg_b,
            ]
        feats.append(img_f)
    X = np.concatenate(feats, axis=0)
    np.savez_compressed(out, X=X, feat_names=np.array(feat_names))
    m = dict(name='test_pseudo_rgb_feats', seconds=round(time.time() - t0, 1), n_test_images=len(k0), X=list(X.shape),
             device='cpu (1 thread loop)', peak_rss_MB=paths.peak_rss_mb())
    print('[rgb_feats]', m, flush=True)
    return m


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else None)
