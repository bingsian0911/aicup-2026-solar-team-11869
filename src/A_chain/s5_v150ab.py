# -*- coding: utf-8 -*-
"""Fuse detector and classifier scores and prune grayscale hotspot candidates."""
import os, sys, json, copy, pickle
from collections import defaultdict
import numpy as np
import cv2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402
from lib import logit, zscore, load_tta3  # noqa: E402
C = lib.C

HOTSPOT_REASON = '研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。'


def official_lr_score(cache, gd):
    """官方物理 LR：官方 G01–G04 的 18 維模組物理特徵，LogisticRegression(C=0.2, balanced)；測試端 G、T 兩種輸入的決策值平均。"""
    off_z = np.load(cache('official_phys_cache.npz'))
    tr_y = gd['tr_y']; tr_g = gd['tr_g']; g14 = np.isin(tr_g, ['G01', 'G02', 'G03', 'G04'])
    sc_off = StandardScaler().fit(off_z['X_tr'][g14])
    lr_off = LogisticRegression(C=0.2, class_weight='balanced', max_iter=500).fit(sc_off.transform(off_z['X_tr'][g14]), tr_y[g14])
    return 0.5 * (np.clip(lr_off.decision_function(sc_off.transform(off_z['X_te_G'])), -6.0, 6.0) +
                  np.clip(lr_off.decision_function(sc_off.transform(off_z['X_te_T'])), -6.0, 6.0))


def grand8(cache, gd):
    tb5 = np.load(cache('b5_test.npy'))
    tw4m_vlm = load_tta3(cache('w4m_vlm_s0_test_pseudo_tta3.npz'))
    tb5_vlm = load_tta3(cache('b5_vlm_s0_test_pseudo_tta3.npz'))
    vlm_6 = np.mean([logit(np.load(cache(f'{a}_{arm}_s0_vlm3_ema_test_pseudo_p.npy'))) for a in ('swin_small', 'convnext_small', 'effnetv2_m') for arm in ('G', 'T')], axis=0)
    off_GT_b = official_lr_score(cache, gd)
    z_b5 = zscore(logit(np.clip(tb5, 1e-4, 1 - 1e-4)))
    z_b5v = zscore(logit(np.clip(tb5_vlm, 1e-4, 1 - 1e-4)))
    z_w4mv = zscore(logit(np.clip(tw4m_vlm, 1e-4, 1 - 1e-4)))
    z_vlm6 = zscore(vlm_6)
    z_off = zscore(off_GT_b)
    z_vlm8 = 0.50 * z_vlm6 + 0.25 * z_b5v + 0.25 * z_w4mv
    grand = 0.30 * z_b5 + 0.35 * z_vlm8 + 0.35 * z_off
    return grand, tb5, tb5_vlm, tw4m_vlm


def run(v145b_path, out_a, out_b, mode='frozen'):
    cache = lib.Cache(mode)
    v145b = lib.load_json(v145b_path)
    k_pseudo = set(pickle.load(open(os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl'), 'rb')))
    k_gray = sorted([k for k in v145b if '/IR/' in k and k not in k_pseudo])
    k0 = sorted(k_pseudo)

    # STEP 1：灰階 IR 群集保底剪枝
    sc = pickle.load(open(lib.asset('test_scene_clusters.pkl'), 'rb'))
    if isinstance(sc, dict) and 'ir_to_cluster' in sc: ir2c = sc['ir_to_cluster']
    elif isinstance(sc, dict) and any('/IR/' in str(k) for k in sc.keys()): ir2c = sc
    else:
        ir2c = {}
        for kk, vv in sc.items():
            if isinstance(vv, dict) and any('/IR/' in str(x) for x in vv.keys()): ir2c = vv; break
            if isinstance(vv, (list, set)) and any('/IR/' in str(x) for x in vv):
                for x in vv: ir2c[x] = kk

    gd = np.load(cache('gray_b5_w5.npz'), allow_pickle=True)
    te_b5 = gd['te_b5']
    sw_v3 = np.load(cache('swin_small_G_s0_vlm3_ema_test_gray_p.npy'))
    cx_v3 = np.load(cache('convnext_small_G_s0_vlm3_ema_test_gray_p.npy'))
    ef_v3 = np.load(cache('effnetv2_m_G_s0_vlm3_ema_test_gray_p.npy'))
    sw_r13 = np.load(cache('r13_swin_small_G_s0_ema_test_gray_p.npy'))
    cx_r13 = np.load(cache('r13_convnext_small_G_s0_ema_test_gray_p.npy'))
    ef_r13 = np.load(cache('r13_effnetv2_m_G_s0_ema_test_gray_p.npy'))
    vlm_g_lg = (logit(sw_v3) + logit(cx_v3) + logit(ef_v3)) / 3.0
    vlm_g_max = np.maximum.reduce([sw_v3, cx_v3, ef_v3])
    r13_g_mean = (sw_r13 + cx_r13 + ef_r13) / 3.0
    gray_score = 0.65 * zscore(vlm_g_lg) + 0.35 * zscore(logit(np.clip(te_b5, 1e-4, 1 - 1e-4)))

    gray_hot_refs = []
    g_idx = 0
    for k in k_gray:
        for oi, o in enumerate(v145b[k]):
            if o['label'] in ('solar_panel', 'hotspot'):
                if o['label'] == 'hotspot':
                    gray_hot_refs.append((k, oi, g_idx))
                g_idx += 1
    assert g_idx == len(te_b5) and len(gray_hot_refs) == 131, (g_idx, len(te_b5), len(gray_hot_refs))
    by_cl = defaultdict(list)
    for k, oi, gi in gray_hot_refs:
        cl = ir2c.get(k, -1)
        by_cl[cl].append((float(gray_score[gi]), float(te_b5[gi]), float(vlm_g_max[gi]), float(r13_g_mean[gi]), k, oi, gi))
    gray_prune_set = set()
    kept_clusters = set()
    for cl, rows in by_cl.items():
        rows.sort(key=lambda x: -x[0])
        kept_clusters.add(cl)
        for r in rows[1:]:
            sc_, b5_, vmax_, r13_, k, oi, gi = r
            if vmax_ < 0.05 and not (b5_ >= 0.55 and r13_ >= 0.85):
                gray_prune_set.add((k, oi))
    assert len(kept_clusters) == 54, f'Expected 54 clusters, got {len(kept_clusters)}'
    print(f'Gray-IR pruning: prune={len(gray_prune_set)} (131 -> {131-len(gray_prune_set)}), clusters preserved={len(kept_clusters)}/54')
    sub_150a = copy.deepcopy(v145b)
    for k, oi in gray_prune_set:
        obj = sub_150a[k][oi]
        assert obj['label'] == 'hotspot'
        obj['label'] = 'solar_panel'
        if 'reason' in obj:
            del obj['reason']

    # STEP 2：偽彩色 GRAND-8
    v87 = lib.load_json(os.path.join(C.F_SUBS, 'v87f.json'))
    mods87 = {k: [o for o in v87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in k0}
    grid_meta = []
    for k in k0:
        for j, o in enumerate(mods87[k]):
            grid_meta.append((k, j, lib.quad4(o['points'])))
    f145 = np.zeros(len(grid_meta), bool)
    grid_to_145 = {}
    off = 0
    for k in k0:
        n_m = len(mods87[k])
        objs145 = v145b[k]
        c145 = [lib.quad4(o['points']).mean(0) if o['label'] in ('solar_panel', 'hotspot') else None for o in objs145]
        for j in range(n_m):
            gi = off + j
            q = grid_meta[gi][2]
            qp = q.reshape(-1, 1, 2)
            qc = q.mean(0)
            matched_oi = None
            for oi, o in enumerate(objs145):
                if o['label'] == 'hotspot' and cv2.pointPolygonTest(qp, (float(c145[oi][0]), float(c145[oi][1])), False) >= 0:
                    matched_oi = oi; f145[gi] = True; break
            if matched_oi is None:
                best_d = 1e9
                for oi, o in enumerate(objs145):
                    if o['label'] == 'solar_panel':
                        d = float(np.linalg.norm(c145[oi] - qc))
                        if d < best_d:
                            best_d = d; matched_oi = oi
                if best_d > 25.0:
                    matched_oi = None
            if matched_oi is not None:
                grid_to_145[gi] = (k, matched_oi, objs145[matched_oi]['label'])
        off += n_m

    grand, tb5, tb5_vlm, tw4m_vlm = grand8(cache, gd)
    ext1280 = f145 & (tb5 < 0.05)
    del_base = f145 & (~ext1280) & (tb5_vlm <= 0.01) & (tw4m_vlm <= 0.01)
    add_mask = (~f145) & ((tb5 >= 0.15) | (tb5_vlm > 0.01) | (tw4m_vlm > 0.01)) & (grand >= 1.40)

    def apply_pseudo_edits(base_sub, del_mask, add_mask_in):
        sub = copy.deepcopy(base_sub)
        n_del = n_add = 0
        for gi in np.flatnonzero(del_mask):
            if gi in grid_to_145:
                k, oi, lbl = grid_to_145[gi]
                if sub[k][oi]['label'] == 'hotspot':
                    sub[k][oi]['label'] = 'solar_panel'
                    sub[k][oi].pop('reason', None)
                    n_del += 1
        for gi in np.flatnonzero(add_mask_in):
            if gi in grid_to_145:
                k, oi, lbl = grid_to_145[gi]
                if sub[k][oi]['label'] == 'solar_panel':
                    sub[k][oi]['label'] = 'hotspot'
                    sub[k][oi]['reason'] = HOTSPOT_REASON
                    n_add += 1
            else:
                k, _, q = grid_meta[gi]
                sub[k].append({'label': 'hotspot', 'points': [[round(float(x), 1), round(float(y), 1)] for x, y in q], 'reason': HOTSPOT_REASON})
                n_add += 1
        return sub, n_del, n_add

    sub_150b, del_b, add_b = apply_pseudo_edits(sub_150a, del_base & (grand < 0.40), add_mask)
    for p, s in ((out_a, sub_150a), (out_b, sub_150b)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(s, f, ensure_ascii=False, allow_nan=False)
    info = dict(gray_pruned=len(gray_prune_set), clusters_kept=len(kept_clusters), pseudo_del=del_b, pseudo_add=add_b,
                counts_v150a=lib.counts(sub_150a), counts_v150b=lib.counts(sub_150b), cache_used=cache.used)
    print('[v150a/b]', info)
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'frozen')
