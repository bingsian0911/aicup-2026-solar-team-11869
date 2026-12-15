# -*- coding: utf-8 -*-
"""比對兩個 submission.json：SHA、各類數量、逐物件 label／reason／座標、多邊形 IoU。
等級：A＝SHA 相同；B＝每張圖物件數與 label 逐一相同且最小多邊形 IoU ≥ 0.99；否則 C（列出差異）。
用法：python compare_sub.py <a.json> <b.json>"""
import sys, json
from shapely.geometry import Polygon
import lib


def piou(p, q):
    a = Polygon(p).buffer(0); b = Polygon(q).buffer(0)
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 1.0


def compare(pa, pb):
    ha, hb = lib.sha256(pa), lib.sha256(pb)
    A, B = lib.load_json(pa), lib.load_json(pb)
    res = dict(sha_a=ha, sha_b=hb, sha_equal=ha == hb, counts_a=lib.counts(A), counts_b=lib.counts(B))
    if ha == hb:
        res.update(level='A', min_iou=1.0, n_label_diff=0, n_reason_diff=0, n_points_diff=0, n_images_diff=0)
        return res
    keys_equal = set(A) == set(B)
    n_img = n_lab = n_rea = n_pts = n_len = 0
    min_iou = 1.0
    lab_examples = []
    for k in sorted(set(A) | set(B)):
        oa, ob = A.get(k, []), B.get(k, [])
        if oa != ob:
            n_img += 1
        if len(oa) != len(ob):
            n_len += 1
            continue
        for i, (x, y) in enumerate(zip(oa, ob)):
            if x['label'] != y['label']:
                n_lab += 1
                if len(lab_examples) < 10:
                    lab_examples.append((k, i, x['label'], y['label']))
            if x.get('reason') != y.get('reason'):
                n_rea += 1
            if x['points'] != y['points']:
                n_pts += 1
                min_iou = min(min_iou, piou(x['points'], y['points']))
    level = 'B' if (keys_equal and n_len == 0 and n_lab == 0 and min_iou >= 0.99) else 'C'
    res.update(level=level, keys_equal=keys_equal, n_images_diff=n_img, n_images_len_diff=n_len, n_label_diff=n_lab,
               n_reason_diff=n_rea, n_points_diff=n_pts, min_iou=min_iou, label_diff_examples=lab_examples)
    return res


if __name__ == '__main__':
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=1))
