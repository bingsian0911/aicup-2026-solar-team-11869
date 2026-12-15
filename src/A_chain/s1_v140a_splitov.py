# -*- coding: utf-8 -*-
r"""v139a → v140a（SPLITOV：EO 合併框一換二）。
原程式：05_實驗\cmd85\R6\Fable\R13TRI\SPLITOV\splitov.py（split_rule 等）＋ 前檢查\build_cand.py（建版）。
改動：只改路徑（輸入輸出由參數給）；規則、常數、序列化方式逐字不變。
第二成員：P_full 測試 EO 推論快取 Ptest.pkl（conf≥0.25）。
用法：python s1_v140a_splitov.py <v139a.json> <out.json> [frozen|regen]"""
import copy, json, os, pickle, sys
import numpy as np
import shapely

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402

R_LO, R_HI = 1.55, 2.45
A_LO, A_HI = 0.70, 1.30
IOU_AA, IOU_HULL = 0.15, 0.80
MIN_N = 6


def poly_area(q):  # panelerr.poly_area
    q = np.asarray(q, float)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polys(qs):
    return shapely.make_valid(shapely.polygons(np.asarray(qs, float))) if len(qs) else np.array([], dtype=object)


def iou_pair(a, b):
    i = shapely.area(shapely.intersection(a, b)); u = shapely.area(a) + shapely.area(b) - i
    return float(i / u) if u > 0 else 0.0


def split_rule(base, second):
    base = [np.asarray(q, float) for q in base]
    if len(base) < MIN_N or not len(second):
        return list(base), []
    areas = np.array([poly_area(q) for q in base]); med = float(np.median(areas))
    r = areas / med
    sec = [np.asarray(q, float) for q in second]
    sp = polys(sec); bp = polys(base)
    sa = np.array([poly_area(q) for q in sec]); sr = sa / med
    cen = shapely.points(np.array([q.mean(0) for q in sec]))
    fires, drop = [], set()
    for i in np.flatnonzero((r >= R_LO) & (r <= R_HI)):
        inside = np.flatnonzero(shapely.contains(bp[i], cen))
        if len(inside) != 2:
            continue
        a1, a2 = int(inside[0]), int(inside[1])
        if not all(A_LO <= sr[k] <= A_HI for k in (a1, a2)):
            continue
        if iou_pair(sp[a1], sp[a2]) >= IOU_AA:
            continue
        hull = shapely.convex_hull(shapely.union(sp[a1], sp[a2]))
        if iou_pair(hull, bp[i]) < IOU_HULL:
            continue
        fires.append((int(i), a1, a2)); drop.add(int(i))
    new = [q for j, q in enumerate(base) if j not in drop]
    for _, a1, a2 in fires:
        new += [sec[a1], sec[a2]]
    return new, fires


def run(in_path, out_path, mode='frozen'):
    cache = lib.Cache(mode)
    sub = lib.load_json(in_path)
    P = pickle.load(open(cache('Ptest.pkl'), 'rb'))['res']
    new = copy.deepcopy(sub)
    n_fire = n_drop = n_img = 0
    for k in sorted(sub):
        if '/EO/' not in k:
            continue
        objs = sub[k]
        pidx = [j for j, o in enumerate(objs) if o['label'] == 'solar_panel']
        base = [np.asarray(objs[j]['points'], float) for j in pidx]
        pl = [(c, np.asarray(q, float)) for c, q in P.get(k, []) if c >= 0.25]
        _, fires = split_rule(base, [q for _, q in pl])
        if not fires:
            continue
        bp = polys(base)
        replace = {}
        for i, a1, a2 in fires:
            n_fire += 1
            na = polys([pl[a1][1], pl[a2][1]])
            others = [j for j in range(len(base)) if j != i]
            if others:
                inter = shapely.area(shapely.intersection(na[:, None], bp[others][None, :]))
                amin = np.minimum(shapely.area(na)[:, None], shapely.area(bp[others])[None, :])
                if (inter / np.maximum(amin, 1e-12) > 0.50).any():
                    n_drop += 1
                    continue
            replace[pidx[i]] = [pl[a1][1], pl[a2][1]]
        if not replace:
            continue
        n_img += 1
        out = []
        for j, o in enumerate(objs):
            if j in replace:
                for q in replace[j]:
                    o2 = copy.deepcopy(o); o2['points'] = [[float(x), float(y)] for x, y in q]
                    out.append(o2)
            else:
                out.append(o)
        new[k] = out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(new, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False)
    info = dict(K_fired=n_fire, dropped_iomin=n_drop, K_applied=n_fire - n_drop, images_changed=n_img,
                counts=lib.counts(new), cache_used=cache.used)
    print('[v140a]', info)
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'frozen')
