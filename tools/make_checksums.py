# -*- coding: utf-8 -*-
r"""寫 checksums/expected_outputs.csv（A 鏈與 C 段每版的預期 SHA-256）與 checksums/weights_hf_torchhome.csv；
--verify：逐檔核對 checksums/weights_*.csv 列出的權重 SHA-256（約 1–2 分鐘），結果印出不符者。"""
import os, sys, csv, json, hashlib

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(PKG, 'checksums')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest().upper()


def write_expected():
    rows = []
    a = json.load(open(os.path.join(PKG, 'out', 'A_frozen', 'chain_report.json'), encoding='utf-8'))
    rows.append(dict(stage='A start', version='v139a', file='frozen/submissions/v139a.json', sha256=a['start_sha'], level='（輸入）'))
    for v, s in a['steps'].items():
        if 'sha256' not in s:
            continue
        rows.append(dict(stage='A', version=v, file='out/A_frozen/%s.json' % v, sha256=s['sha256'], level=s['compare_vs_uploaded']['level']))
    p = os.path.join(PKG, 'out', 'C_raw', 'stages.json')
    if os.path.exists(p):
        c = json.load(open(p, encoding='utf-8'))
        for k in ('s0:v52', 's1:v87f', 's2:v105c', 's3:v133a', 's4_gpu_chain:v134a', 's5_chain:v138a', 's6_from_v138a:v139a'):
            if k in c:
                st, v = k.split(':')
                rows.append(dict(stage='C ' + st, version=v, file='out/C_raw/%s.json' % v, sha256=c[k]['sha256'], level=c[k]['level']))
    with open(os.path.join(CK, 'expected_outputs.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('expected_outputs.csv', len(rows))
    rows = []
    for d in ('hf', 'torch_home'):
        for dp, _, fs in os.walk(os.path.join(PKG, 'weights', d)):
            for fn in sorted(fs):
                q = os.path.join(dp, fn)
                if os.path.islink(q):
                    continue
                rows.append(dict(file=os.path.relpath(q, PKG).replace(os.sep, '/'), bytes=os.path.getsize(q), sha256=sha(q)))
    with open(os.path.join(CK, 'weights_hf_torchhome.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('weights_hf_torchhome.csv', len(rows))


def verify():
    bad, n = [], 0
    for fn in sorted(os.listdir(CK)):
        if not (fn.startswith('weights') and fn.endswith('.csv')):
            continue
        for r in csv.DictReader(open(os.path.join(CK, fn), encoding='utf-8-sig')):
            col = next((c for c in ('file', 'package_path', 'path', 'dst', 'old_relpath(AI-CUP 根)') if c in r), None)
            sc = next((c for c in r if c.lower().startswith('sha256')), None)
            if not col or not sc or not r[col]:
                continue
            base = os.path.join(PKG, 'weights', 'C_raw') if col.startswith('old_relpath') else PKG
            p = os.path.join(base, *r[col].replace('\\', '/').split('/'))
            n += 1
            if not os.path.exists(p) or sha(p) != r[sc].upper():
                bad.append((fn, r[col]))
    print('verified', n, 'files; mismatches', len(bad))
    for b in bad:
        print('  ', b)


if __name__ == '__main__':
    verify() if '--verify' in sys.argv else write_expected()
