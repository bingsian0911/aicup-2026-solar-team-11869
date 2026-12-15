# -*- coding: utf-8 -*-
r"""A：規則鏈 v139a → v140a → v143a → v145a → v145b → v150a → v150b → v151a。
每一步的輸入都是上一步「本次重建」的輸出（不讀上傳檔）。每步算 SHA 並與當時上傳檔比對，最後跑官方 make_submission.py --check。
用法：
  python src\A_chain\run_chain.py                      # 凍結快取、起點 frozen\submissions\v139a.json
  python src\A_chain\run_chain.py --mode regen         # 用 B 步驟重新推論的快取（out\B_regen_cache\，缺的檔退回凍結）
  python src\A_chain\run_chain.py --start out\C_raw\v139a.json --tag fromC   # 起點換成 C 步驟由原始資料重建的 v139a
輸出：out\A_<tag>\v140a.json … v151a.json、chain_report.json"""
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
sys.path.insert(0, HERE)
import lib  # noqa: E402
import compare_sub  # noqa: E402
C = lib.C

EXPECTED = {
    'v140a': 'C1E1E687AA485D2B9D0345161EA4BBF7CDC8582FAC6003229C9A2CD4A3D0E2F0',
    'v143a': 'A895EE7153EF6270',
    'v145a': '196F44AC054F9B6E',
    'v145b': 'AA2DD4AB85D739F2',
    'v150a': '60F127FFE74E6F11',
    'v150b': '9A078DEFD2649D5A',
    'v151a': '504261EA0C23BE39',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='frozen', choices=['frozen', 'regen'])
    ap.add_argument('--start', default=os.path.join(C.F_SUBS, 'v139a.json'))
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    tag = a.tag or a.mode
    O = os.path.join(C.OUT, f'A_{tag}')
    os.makedirs(O, exist_ok=True)
    p = {v: os.path.join(O, f'{v}.json') for v in EXPECTED}
    import s1_v140a_splitov as S1, s2_v143a_maskclip as S2, s3_v145a_textopt as S3
    import s4_v145b_w5fuse as S4, s5_v150ab as S5, s6_v151a_mega as S6
    rep = dict(mode=a.mode, start=a.start, start_sha=lib.sha256(a.start), steps={})
    print('start', a.start, rep['start_sha'])
    steps = [
        ('v140a', lambda: S1.run(a.start, p['v140a'], a.mode)),
        ('v143a', lambda: S2.run(p['v140a'], p['v143a'], a.mode)),
        ('v145a', lambda: S3.run(p['v143a'], p['v145a'], a.mode)),
        ('v145b', lambda: S4.run(p['v145a'], p['v140a'], p['v145b'], a.mode)),
        ('v150ab', lambda: S5.run(p['v145b'], p['v150a'], p['v150b'], a.mode)),
        ('v151a', lambda: S6.run(p['v150b'], p['v151a'], a.mode)),
    ]
    T0 = time.time()
    for name, fn in steps:
        t = time.time()
        info = fn()
        sec = time.time() - t
        info = {k: v for k, v in info.items() if k not in ('del_keys', 'add_keys')}
        rep['steps'][name] = dict(seconds=round(sec, 1), info=info)
        for v in (['v150a', 'v150b'] if name == 'v150ab' else [name]):
            h = lib.sha256(p[v])
            ref = os.path.join(C.FROZEN, 'reference_uploaded', f'{v}.json')
            cmp = compare_sub.compare(p[v], ref)
            ok = h.startswith(EXPECTED[v])
            rep['steps'].setdefault(v, {}).update(sha256=h, expected_prefix=EXPECTED[v], identical=ok,
                                                  compare_vs_uploaded={k: cmp[k] for k in cmp if k not in ('sha_a', 'sha_b')})
            print(f'== {v}: SHA {h[:16]}  expected {EXPECTED[v][:16]}  {"IDENTICAL" if ok else "DIFFERENT"}  level={cmp["level"]}  ({sec:.1f} s)', flush=True)
    rep['total_seconds'] = round(time.time() - T0, 1)
    rc, txt = lib.official_check(p['v151a'])
    rep['official_check_v151a'] = dict(returncode=rc, output=txt[-3000:])
    print('official make_submission.py --check v151a: rc =', rc)
    print(txt[-1500:])
    json.dump(rep, open(os.path.join(O, 'chain_report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('total', rep['total_seconds'], 's')


if __name__ == '__main__':
    main()
