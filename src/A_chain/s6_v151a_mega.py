# -*- coding: utf-8 -*-
"""Apply the final pseudo-color infrared score fusion."""
import os, sys, json, copy, pickle
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import lib  # noqa: E402
from lib import logit, zscore, load_tta3  # noqa: E402
import s5_v150ab as S5  # noqa: E402
C = lib.C

HOTSPOT_REASON = S5.HOTSPOT_REASON


def mega_components(cache):
    gd = np.load(cache('gray_b5_w5.npz'), allow_pickle=True)
    grand8, tb5, _, _ = S5.grand8(cache, gd)
    off_rgb = load_tta3(cache('off_rgb_yolo11m_s0_test_pseudo_rgb_tta3.npz'))
    z_off_rgb = zscore(logit(np.clip(off_rgb, 1e-4, 1 - 1e-4)))
    hgb5 = np.load(cache('offT_rgb42_trees_test_pseudo.npz'))['te_hgb']
    z_hgb5 = zscore(hgb5)
    r21_b_e = np.load(cache('r21_effnetv2_m_G_test_pseudo_B_p.npy'))
    r21_b_s = np.load(cache('r21_swin_small_G_test_pseudo_B_p.npy'))
    r21_b_c = np.load(cache('r21_convnext_small_G_test_pseudo_B_p.npy'))
    z_r21_b = zscore((zscore(logit(r21_b_e)) + zscore(logit(r21_b_s)) + zscore(logit(r21_b_c))) / 3.0)
    bp99 = np.load(cache('test_pseudo_rgb_feats.npz'))['X'][:, 3]
    z_bp99 = zscore(np.clip(bp99, -50, 120))
    mega_a = 0.25 * grand8 + 0.25 * z_off_rgb + 0.20 * z_hgb5 + 0.15 * z_r21_b + 0.15 * z_bp99
    return dict(mega=mega_a, off_rgb=off_rgb, z_hgb5=z_hgb5, bp99=bp99, tb5=tb5, z_r21_b=z_r21_b, grand8=grand8)


def run(v150b_path, out_path, mode='frozen'):
    cache = lib.Cache(mode)
    v150b = lib.load_json(v150b_path)
    v87 = lib.load_json(os.path.join(C.F_SUBS, 'v87f.json'))
    k0 = sorted(pickle.load(open(os.path.join(C.F_CACHE, 'b5_arm1_test_pseudo.pkl'), 'rb')))
    mods87 = {k: [o for o in v87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in k0}
    M = mega_components(cache)
    mega_a, off_rgb, z_hgb5, bp99, tb5, z_r21_b = M['mega'], M['off_rgb'], M['z_hgb5'], M['bp99'], M['tb5'], M['z_r21_b']

    v150_rows = []
    off = 0
    matched = 0
    for k in k0:
        q87 = np.stack([lib.quad4(o['points']) for o in mods87[k]])
        c87 = q87.mean(1)
        m_sub = mega_a[off:off + len(q87)]
        rgb_sub = off_rgb[off:off + len(q87)]
        hgb_sub = z_hgb5[off:off + len(q87)]
        bp_sub = bp99[off:off + len(q87)]
        b5_sub = tb5[off:off + len(q87)]
        r21_sub = z_r21_b[off:off + len(q87)]
        for oi, o in enumerate(v150b[k]):
            if o['label'] not in ('solar_panel', 'hotspot'): continue
            c = lib.quad4(o['points']).mean(0)
            dists = np.linalg.norm(c87 - c[None, :], axis=1)
            j = int(np.argmin(dists))
            if dists[j] <= 12.0:
                matched += 1
                v150_rows.append(dict(k=k, oi=oi, is_hot=(o['label'] == 'hotspot'), mega=float(m_sub[j]), rgb=float(rgb_sub[j]),
                                      hgb=float(hgb_sub[j]), bp99=float(bp_sub[j]), b5=float(b5_sub[j]), r21b=float(r21_sub[j])))
        off += len(q87)
    hots = [r for r in v150_rows if r['is_hot']]
    pans = [r for r in v150_rows if not r['is_hot']]
    print(f'Mapped v150b test_pseudo modules: {matched} | hotspots={len(hots)}, panels={len(pans)}')
    hots_asc = sorted(hots, key=lambda r: r['mega'])
    pans_desc = sorted(pans, key=lambda r: -r['mega'])
    del_160 = [r for r in hots_asc if r['rgb'] < 0.05][:160]
    add_200 = pans_desc[:200]

    sub = copy.deepcopy(v150b)
    del_set = {(r['k'], r['oi']) for r in del_160}
    add_set = {(r['k'], r['oi']) for r in add_200}
    assert len(del_set & add_set) == 0
    n_del = n_add = 0
    for (k, oi) in del_set:
        o = sub[k][oi]
        assert o['label'] == 'hotspot'
        o['label'] = 'solar_panel'
        o.pop('reason', None)
        n_del += 1
    for (k, oi) in add_set:
        o = sub[k][oi]
        assert o['label'] == 'solar_panel'
        o['label'] = 'hotspot'
        o['reason'] = HOTSPOT_REASON
        n_add += 1
    print(f"  DEL stats: MEGA max={max(r['mega'] for r in del_160):+.2f} | mean RGB={np.mean([r['rgb'] for r in del_160]):.3f} | mean HGB5={np.mean([r['hgb'] for r in del_160]):+.2f} | mean Bp99={np.mean([r['bp99'] for r in del_160]):+.1f}")
    print(f"  ADD stats: MEGA min={min(r['mega'] for r in add_200):+.2f} | mean RGB={np.mean([r['rgb'] for r in add_200]):.3f} | mean HGB5={np.mean([r['hgb'] for r in add_200]):+.2f} | mean Bp99={np.mean([r['bp99'] for r in add_200]):+.1f} | mean R21B={np.mean([r['r21b'] for r in add_200]):+.2f}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    info = dict(matched=matched, deleted=n_del, added=n_add, counts=lib.counts(sub), cache_used=cache.used,
                del_keys=sorted(del_set), add_keys=sorted(add_set))
    print('[v151a]', {k: v for k, v in info.items() if k not in ('del_keys', 'add_keys')})
    return info


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'frozen')
