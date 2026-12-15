# -*- coding: utf-8 -*-
r"""比對重新推論的快取與凍結快取：.npy、.npz（逐鍵）、.pkl（dict 逐鍵、可巢狀）。
回報：形狀是否相同、最大絕對差、差異元素數（|差|>0）、元素總數、逐位元相同與否。
用法：python compare_cache.py <regen 檔> <frozen 檔>     或  python compare_cache.py --all （比對 out\B_regen_cache 內全部同名檔）"""
import os, sys, json, pickle
import numpy as np
import lib
C = lib.C


def _arr_cmp(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return dict(shape_a=list(a.shape), shape_b=list(b.shape), same_shape=False, n=int(a.size), n_diff=None, max_abs=None)
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        d = np.where(np.isnan(d) & np.isnan(a.astype(np.float64)) & np.isnan(b.astype(np.float64)), 0, d)
        return dict(same_shape=True, n=int(a.size), n_diff=int((d > 0).sum()), max_abs=float(d.max()) if d.size else 0.0)
    eq = (a == b)
    return dict(same_shape=True, n=int(a.size), n_diff=int((~eq).sum()), max_abs=None)


def _flatten(x, pre=''):
    out = {}
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            out.update(_flatten(x[k], f'{pre}/{k}'))
    elif isinstance(x, (list, tuple)):
        try:
            out[pre] = np.asarray(x, dtype=np.float64)
        except Exception:
            out[pre + '#len'] = np.asarray(len(x))
            for i, v in enumerate(x):
                out.update(_flatten(v, f'{pre}[{i}]'))
    elif isinstance(x, (str, bytes)) or x is None:
        out[pre] = np.asarray(str(x))
    else:
        out[pre] = x
    return out


def load_any(p):
    if p.endswith('.npy'):
        return {'': np.load(p, allow_pickle=True)}
    if p.endswith('.npz'):
        z = np.load(p, allow_pickle=True)
        return {k: z[k] for k in z.files}
    with open(p, 'rb') as f:
        return _flatten(pickle.load(f))


def compare(pa, pb):
    A, B = load_any(pa), load_any(pb)
    keys = sorted(set(A) | set(B))
    per = {}
    tot_n = tot_d = 0; mx = 0.0; ok_shape = True
    for k in keys:
        if k not in A or k not in B:
            per[k] = dict(missing='a' if k not in A else 'b'); ok_shape = False; continue
        try:
            r = _arr_cmp(A[k], B[k])
        except Exception as e:
            r = dict(error=repr(e), same_shape=False)
        per[k] = r
        if not r.get('same_shape'):
            ok_shape = False; continue
        tot_n += r['n']; tot_d += r['n_diff'] or 0
        if r.get('max_abs') is not None:
            mx = max(mx, r['max_abs'])
    return dict(regen=pa, frozen=pb, sha_equal=lib.sha256(pa) == lib.sha256(pb), keys=len(keys), same_shapes=ok_shape,
                n_values=tot_n, n_diff=tot_d, max_abs_diff=mx,
                worst_keys=sorted(((k, v.get('max_abs') or 0) for k, v in per.items() if isinstance(v, dict)), key=lambda t: -t[1])[:5])


if __name__ == '__main__':
    if sys.argv[1] == '--all':
        R = C.cache_dir('regen'); res = []
        for fn in sorted(os.listdir(R)):
            f = os.path.join(R, fn)
            if os.path.isfile(f) and os.path.exists(os.path.join(C.F_CACHE, fn)):
                res.append(compare(f, os.path.join(C.F_CACHE, fn)))
                print(json.dumps(res[-1], ensure_ascii=False))
        json.dump(res, open(os.path.join(R, '_compare_all.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    else:
        print(json.dumps(compare(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=1))
