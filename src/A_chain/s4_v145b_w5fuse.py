# -*- coding: utf-8 -*-
r"""v145a → v145b（偽彩色 IR hotspot：B5×W5 幾何軟融合換層＋TEXT 群集保護；EO crack 還原為 v140a 座標）。
原程式：05_實驗\cmd85\R13_W5FUSE\build_v145b.py；ext1280 層取自 05_實驗\cmd85\R7\INDIAFULL\s6_build.ext_layer
（ext_hsd 1280 測試偵測的 R0 ≥ 0.5，R0 = 05_實驗\p46rh7\s3_eval.score）。
改動：只改路徑；B5 舊選集 sel_b5 以「B5 五種子平均 ≥ τ_B5」重算並與凍結 sel_final5_V1.npy 核對（原 s6_build 的同一核對）。
用法：python s4_v145b_w5fuse.py <v145a.json> <v140a.json> <out.json> [frozen|regen]"""
import os, sys, json, pickle
import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402
C = lib.C

TAU_B5 = 0.2546632081270218
B5N = ['arm1', 'seed1', 'seed2', 'seed3', 'seed4']


def poly(pts):
    p = Polygon(pts) if len(pts) >= 3 else Polygon([(pts[0][0], pts[0][1]), (pts[1][0], pts[0][1]), (pts[1][0], pts[1][1]), (pts[0][0], pts[1][1])])
    return p if p.is_valid else p.buffer(0)


def match_objs(objs, mods):
    po = [poly(o['points']) for o in objs]
    pm = [poly(m['points']) for m in mods]
    pairs = []
    for i, a in enumerate(po):
        if a.area <= 0: continue
        for j, b in enumerate(pm):
            if b.area <= 0: continue
            inter = a.intersection(b).area
            if inter <= 0: continue
            iou = inter / (a.area + b.area - inter)
            if iou >= 0.5:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    res = [-1] * len(objs)
    used_i, used_j = set(), set()
    for iou, i, j in pairs:
        if i not in used_i and j not in used_j:
            res[i] = j; used_i.add(i); used_j.add(j)
    return res


def geom_score(b, g, t):
    return (np.maximum(b, 0.0) ** 0.75) * ((0.5 * (g + t) + 0.05) ** 0.25)


def keys_and_mods():
    k0 = sorted(pickle.load(open(os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl'), 'rb')))
    s87 = lib.load_json(os.path.join(C.F_SUBS, 'v87f.json'))
    mods = {k: [o for o in s87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in k0}
    return k0, mods


def b5_scores(cache, k0):
    Ts = [pickle.load(open(cache(f'e1cens_{nm}.pkl'), 'rb'))['test'] for nm in B5N]
    return np.concatenate([np.mean([t[k] for t in Ts], 0) for k in k0])


def ext_layer(cache, k0, mods):
    EXT = pickle.load(open(cache('ext_hsd_test_dets_1280.pkl'), 'rb'))
    return np.concatenate([np.asarray(lib.r0_score([o['points'] for o in mods[k]], EXT[k]), float) for k in k0]) >= 0.5


def run(v145a_path, v140a_path, out_path, mode='frozen'):
    cache = lib.Cache(mode)
    # 1. τ：D46 同數量校準（外部開發尺，不看測試）
    meta = pickle.load(open(lib.asset('w5_eval_meta.pkl'), 'rb'))
    d46_b5 = np.concatenate([np.asarray(it['b5c'], float) for it in meta['d46']])
    d46_ign = np.concatenate([np.asarray(it['ign'], bool) for it in meta['d46']])
    d46_g = 0.5 * (np.load(lib.asset('w5_G_s0_d46_C.npy')) + np.load(lib.asset('w5_G_s1_d46_C.npy')))
    d46_t = 0.5 * (np.load(lib.asset('w5_T_s0_d46_C.npy')) + np.load(lib.asset('w5_T_s1_d46_C.npy')))
    m = ~d46_ign
    n_ref = int((d46_b5[m] >= TAU_B5).sum())
    d46_s = geom_score(d46_b5[m], d46_g[m], d46_t[m])
    tau = float(np.sort(d46_s)[::-1][n_ref - 1])
    print(f"D46 calibrated tau (n_ref={n_ref}): {tau:.6f}")

    # 2. 模組格、B5、W5、ext1280
    k0, mods = keys_and_mods()
    off = {}; pos = 0
    for k in k0:
        off[k] = pos; pos += len(mods[k])
    tb5 = b5_scores(cache, k0)
    sel_b5 = tb5 >= TAU_B5
    sel_frozen = np.load(os.path.join(C.F_CACHE, 'sel_final5_V1.npy')).astype(bool)
    print(f"sel_b5 (B5>=tau_B5) = {int(sel_b5.sum())}; frozen sel_final5_V1 = {int(sel_frozen.sum())}; identical={np.array_equal(sel_b5, sel_frozen)}")
    if mode == 'frozen':
        assert np.array_equal(sel_b5, sel_frozen)
    assert len(tb5) == len(sel_b5) == pos

    tg = 0.5 * (np.load(cache('w5_G_s0_test_prob.npy')) + np.load(cache('w5_G_s1_test_prob.npy')))
    tt = 0.5 * (np.load(cache('w5_T_s0_test_prob.npy')) + np.load(cache('w5_T_s1_test_prob.npy')))
    tscore = geom_score(tb5, tg, tt)
    sel_new_arm = tscore >= tau
    ext = ext_layer(cache, k0, mods)
    old = sel_b5 | ext
    new = sel_new_arm | ext
    print(f"Raw layer flips (after | ext): add={(new & ~old).sum()}, del={(old & ~new).sum()}  ext1280={int(ext.sum())}")

    # 3. 換層＋TEXT 群集保護
    base = lib.load_json(v145a_path)
    out = lib.load_json(v145a_path)
    reasons = {o['reason'] for v in base.values() for o in v if o['label'] == 'hotspot'}
    assert len(reasons) == 1
    REASON = next(iter(reasons))
    adds, dels, unmatched = [], [], 0
    for k in k0:
        objs = out[k]
        pi = [i for i, o in enumerate(objs) if o['label'] in ('solar_panel', 'hotspot')]
        mi = match_objs([objs[i] for i in pi], mods[k])
        for i, j in zip(pi, mi):
            if j < 0:
                unmatched += 1; continue
            g = off[k] + j; o = objs[i]
            if new[g] and o['label'] == 'solar_panel':
                adds.append((k, i, g))
            elif o['label'] == 'hotspot' and old[g] and not new[g]:
                dels.append((k, i, g))

    cl = pickle.load(open(lib.asset('test_scene_clusters.pkl'), 'rb'))

    def covered(sub, t):
        return {cl[t][k] for k in cl[t] if any(o['label'] == 'hotspot' for o in sub[k])}
    cov0 = {t: covered(base, t) for t in (0.5, 0.7)}
    for k, i, g in adds:
        out[k][i] = {'label': 'hotspot', 'points': out[k][i]['points'], 'reason': REASON}
    for k, i, g in dels:
        out[k][i] = {'label': 'solar_panel', 'points': out[k][i]['points']}
    kept = []
    for t in (0.5, 0.7):
        for grp in sorted(cov0[t] - covered(out, t)):
            cand = sorted([d for d in dels if cl[t][d[0]] == grp and d not in kept], key=lambda d: -tscore[d[2]])
            if cand:
                k, i, g = cand[0]
                out[k][i] = {'label': 'hotspot', 'points': out[k][i]['points'], 'reason': REASON}
                kept.append(cand[0])
    cov1 = {t: covered(out, t) for t in (0.5, 0.7)}
    assert cov0[0.5] <= cov1[0.5] and cov0[0.7] <= cov1[0.7], 'Cluster coverage dropped!'
    print(f"Applied pseudo-IR hotspot swaps: +{len(adds)} / -{len(dels)-len(kept)} (kept_for_TEXT={len(kept)}, unmatched={unmatched})")

    # 4. crack 還原為 v140a 座標
    v140 = lib.load_json(v140a_path)
    n_crk = 0
    for k in out:
        c_out = [i for i, o in enumerate(out[k]) if o['label'] == 'crack']
        c_140 = [o for o in v140[k] if o['label'] == 'crack']
        assert len(c_out) == len(c_140)
        for idx_o, o140 in zip(c_out, c_140):
            out[k][idx_o]['points'] = o140['points']
            n_crk += 1
    assert n_crk == 60
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    info = dict(tau=tau, n_ref=n_ref, adds=len(adds), dels=len(dels) - len(kept), kept_for_text=len(kept), unmatched=unmatched,
                crack_restored=n_crk, counts=lib.counts(out), cache_used=cache.used)
    print('[v145b]', info)
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'frozen')
