# -*- coding: utf-8 -*-
"""逐張量比較兩個 Ultralytics checkpoint 的 model state_dict，並列出中繼資料差異。
用法：python tools/compare_ckpt.py <新 last.pt> <原 last.pt>"""
import sys, torch
a = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
b = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
def sd(x):
    m = x.get('ema') or x.get('model')
    return m.float().state_dict() if hasattr(m, 'state_dict') else m
for key in ('model', 'ema'):
    ma, mb = a.get(key), b.get(key)
    if ma is None or mb is None:
        print(key, 'missing', ma is None, mb is None); continue
    sa, sb = ma.float().state_dict(), mb.float().state_dict()
    nd = 0; mx = 0.0; n = 0
    for k in sa:
        d = (sa[k].float() - sb[k].float()).abs()
        n += d.numel(); nd += int((d > 0).sum()); mx = max(mx, float(d.max()) if d.numel() else 0)
    print(key, 'tensors', len(sa), 'values', n, 'n_diff', nd, 'max_abs', mx)
print('meta keys', sorted(a.keys()))
for k in ('epoch', 'best_fitness', 'date', 'version'):
    print(k, a.get(k), '|', b.get(k))
ta, tb = a.get('train_args', {}), b.get('train_args', {})
print('train_args diff', {k: (ta.get(k), tb.get(k)) for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)})
