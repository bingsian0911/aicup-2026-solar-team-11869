# -*- coding: utf-8 -*-
r"""v140a → v143a（MASKCLIP-B：每個框與影像非黑遮罩多邊形（向外 buffer 1.0 px）相交）。
原程式：05_實驗\cmd85\R9\OPUS\maskclip_v2_test.py（B 臂）＋ 05_實驗\audit_g087\mask_refine.py（nonblack_mask、mask_polygon、to_points）。
改動：只輸出 B 臂；讀圖改 cv2.imdecode（路徑含中文時 cv2.imread 讀不到；同一解碼器）；其餘逐字不變。無模型。
用法：python s2_v143a_maskclip.py <v140a.json> <out.json>"""
import json, os, sys
import numpy as np, cv2
from shapely.geometry import Polygon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402
C = lib.C


def nonblack_mask(img, thr=8):
    m = (img.max(axis=2) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inv = np.pad(1 - m, 1, constant_values=1).astype(np.uint8)
    h, w = inv.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(inv, ff, (0, 0), 0)
    m = m | inv[1:-1, 1:-1]
    return m


def mask_polygon(img, buf=0.5):
    from shapely.ops import unary_union
    m = nonblack_mask(img)
    cs, hier = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ps = []
    for c in cs:
        if len(c) < 3:
            continue
        p = Polygon(c.reshape(-1, 2)).buffer(0)
        if p.area > 0:
            ps.append(p.buffer(buf, join_style=2))
    return unary_union(ps) if ps else None


def to_points(geom, q):
    if geom is None or geom.is_empty:
        return q
    if geom.geom_type != 'Polygon':
        parts = [g for g in getattr(geom, 'geoms', []) if g.geom_type == 'Polygon']
        if not parts:
            return q
        geom = max(parts, key=lambda g: g.area)
    tol = 0.25
    g = geom.simplify(tol)
    while len(g.exterior.coords) - 1 > 100:
        tol *= 1.5
        g = geom.simplify(tol)
    pts = [list(map(float, c)) for c in list(g.exterior.coords)[:-1]]
    return pts if len(pts) >= 3 else q


def run(in_path, out_path, mode='frozen'):
    v = lib.load_json(in_path)
    out = {}
    for k, objs in v.items():
        img = lib.imread(os.path.join(C.DATA, *k.split('/')))
        mp = mask_polygon(img, 1.0)
        out[k] = []
        for o in objs:
            q = o['points']; P = Polygon(q).buffer(0)
            B_ = P.intersection(mp) if mp is not None else P
            o2 = dict(o); o2['points'] = to_points(B_, q); out[k].append(o2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False)
    info = dict(images=len(out), counts=lib.counts(out))
    print('[v143a]', info)
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
