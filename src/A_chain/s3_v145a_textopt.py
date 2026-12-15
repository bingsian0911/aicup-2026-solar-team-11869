# -*- coding: utf-8 -*-
r"""v143a → v145a（TEXTOPT：hotspot 成因句由 BERTScore 在 21 個候選句中選出，替換全部 1,342 個 hotspot 的 reason）。
原程式：05_實驗\cmd85\R13_TEXTOPT\finalize_v145a.py。改動：只改路徑；候選句、評分、選取規則、序列化逐字不變。
參考句只用官方訓練標註的 reason（data\train\*\label）；BERTScore 模型 bert-base-chinese 第 8 層（weights\hf）。
用法：python s3_v145a_textopt.py <v143a.json> <out.json>"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402
import textlib as T  # noqa: E402
import torch  # noqa: E402

EXPECTED = '研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。'


def hm(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return float(len(arr) / np.sum(1.0 / np.maximum(arr, 1e-6)))


def run(in_path, out_path, mode='frozen'):
    rows, ann, gmap = T.load_rows()
    R = T.refs_kfix(rows)
    allS = sorted({r['reason'] for r in rows})
    pos = {s: i for i, s in enumerate(allS)}
    CLS_H = [k for k in sorted(R) if k.startswith('hotspot/')]
    CLS_C = [k for k in sorted(R) if k.startswith('crack/')]
    CIDX = {k: np.array(sorted(pos[s] for s in R[k])) for k in R}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = T.Batch(allS, device=dev)

    splits = []
    for seed in range(6):
        A, Bh = {}, {}
        for k in R:
            idx = CIDX[k]
            rng = np.random.default_rng(1000 + seed * 17 + (hash(k) % 1))
            p = rng.permutation(len(idx)); nA = (len(idx) + 1) // 2
            A[k] = np.sort(idx[p[:nA]]); Bh[k] = np.sort(idx[p[nA:]])
        splits.append((A, Bh))

    v143_raw = open(in_path, 'rb').read()
    v143 = json.loads(v143_raw.decode('utf-8'))
    cur_h = next(o['reason'] for v in v143.values() for o in v if o['label'] == 'hotspot')
    cur_c = next(o['reason'] for v in v143.values() for o in v if o['label'] == 'crack')

    cands = [
        cur_h,
        "研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂、裂紋或電性異常，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為電池片內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或電池片裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組板破裂、內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "推測為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "初步判斷為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，伴隨導電路徑受損及局部電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或電性異常，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，造成導電路徑受損及電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "推測旁路二極體發生異常，導致該區電池串被迫旁通。研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
        "研判為模組內部隱裂或裂紋造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，使導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，造成導電路徑受損、局部電阻上升，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "推測旁路二極體發生異常，導致該區電池串被迫旁通。研判為模組內部隱裂、裂紋或電性異常，造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
        "研判為模組板破裂或電池片內部隱裂裂紋，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂、裂紋或破裂，造成導電路徑受損及局部電阻增加，進而產生異常發熱。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
        "研判為模組內部隱裂或裂紋，造成導電路徑受損及局部電阻增加，進而產生異常溫升。推測旁路二極體發生異常，導致該區電池串被迫旁通。",
    ]

    M = B.score(cands, bs=64)
    vc = B.score([cur_c], bs=1)[0]
    crack_cls = [float(vc[CIDX[k]].max()) for k in CLS_C]

    rows_out = []
    for i, t in enumerate(cands):
        v = M[i]
        h_cls = {k.split('/')[1]: float(v[CIDX[k]].max()) for k in CLS_H}
        comb = hm(list(h_cls.values()) + crack_cls)
        sec = hm([float(np.sort(v[CIDX[k]])[-2]) for k in CLS_H])
        b_comb = [hm([float(v[Bh[k]].max()) for k in CLS_H] + [float(vc[Bh[k]].max()) for k in CLS_C]) for _, Bh in splits]
        rows_out.append((i, comb, min(h_cls.values()), sec, float(np.mean(b_comb)), b_comb, h_cls, t))

    base = rows_out[0]
    print(f"BASE v143a: comb={base[1]:.5f} min={base[2]:.4f} sec={base[3]:.5f} B={base[4]:.5f}")
    ranked = sorted(rows_out[1:], key=lambda x: -(0.55 * x[1] + 0.25 * x[4] + 0.20 * x[2]))
    for rank, x in enumerate(ranked[:10], 1):
        wins = sum(a > b for a, b in zip(x[5], base[5]))
        print(f"#{rank:2d} idx={x[0]} comb={x[1]:.5f}({x[1]-base[1]:+.5f}) min={x[2]:.4f} sec={x[3]:.5f} B={x[4]:.5f}({x[4]-base[4]:+.5f}, {wins}/6)")

    pick = None
    for x in ranked:
        wins = sum(a > b for a, b in zip(x[5], base[5]))
        if wins == 6 and x[2] >= 0.690 and x[1] >= 0.708:
            pick = x; break
    if pick is None:
        for x in ranked:
            wins = sum(a > b for a, b in zip(x[5], base[5]))
            if wins >= 5 and x[2] >= 0.682 and x[1] >= 0.708:
                pick = x; break
    if pick is None:
        pick = ranked[0]
    best_txt = pick[7]
    print(f">>> SELECTED idx={pick[0]} comb={pick[1]:.6f} min={pick[2]:.4f} B={pick[4]:.6f}")
    print('    ', best_txt, '| 與 v145a 上傳句相同' if best_txt == EXPECTED else '| 與 v145a 上傳句不同！')

    out_sub = json.loads(v143_raw.decode('utf-8'))
    n_mod = 0
    for k, objs in out_sub.items():
        for o in objs:
            if o['label'] == 'hotspot':
                o['reason'] = best_txt
                n_mod += 1
    assert n_mod == 1342, n_mod
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_sub, f, ensure_ascii=False, allow_nan=False)
    info = dict(selected_index=int(pick[0]), comb=round(pick[1], 6), min_cls=round(pick[2], 6), B=round(pick[4], 6),
                same_as_uploaded_sentence=(best_txt == EXPECTED), n_hotspot_updated=n_mod, device=dev,
                n_ref_sentences=len(allS), counts=lib.counts(out_sub))
    print('[v145a]', info)
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
