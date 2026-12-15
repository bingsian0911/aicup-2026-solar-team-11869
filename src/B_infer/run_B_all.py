# -*- coding: utf-8 -*-
r"""B：由權重重新推論 A 鏈所用的全部測試端快取，再以重生快取重跑 A 鏈並與 v151a 比對。
依序：YOLO 偵測族（src/B_infer/yolo/run_all.py）→ 模組分類器族（src/B_infer/cls/run_all.py）→ 特徵／HGB5／P_full（src/B_infer/feat/run_all.py）
     → compare_cache --all → run_chain --mode regen（全部用重生檔）→ 逐項歸因（把與凍結不同的檔逐一換回凍結版再跑一次）。
前置：需要 out/A_frozen/v145b.json（灰階模組格）；不存在時本程式會先跑一次 A 鏈（frozen）。
用法：python src/B_infer/run_B_all.py [--skip yolo cls feat]"""
import os, sys, json, time, subprocess, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(PKG, 'src', 'common'))
import lib  # noqa: E402
C = lib.C


def sh(name, args, env=None):
    t = time.time()
    print('>>', name, ' '.join(args), flush=True)
    r = subprocess.call([sys.executable, '-u'] + args, env=dict(os.environ, PYTHONUTF8='1', **(env or {})), cwd=PKG)
    sec = time.time() - t
    print(f'<< {name}: rc={r} {sec:.1f} s', flush=True)
    return dict(name=name, rc=r, seconds=round(sec, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--skip', nargs='*', default=[]); a = ap.parse_args()
    rep = dict(start=time.strftime('%Y-%m-%d %H:%M:%S'), steps=[])
    T0 = time.time()
    if not os.path.exists(os.path.join(C.OUT, 'A_frozen', 'v145b.json')):   # 灰階模組格取自 A 鏈的 v145b
        rep['steps'].append(sh('chain_frozen_first', [os.path.join('src', 'A_chain', 'run_chain.py'), '--mode', 'frozen']))
    S = os.path.join('src', 'B_infer')
    if 'yolo' not in a.skip:
        rep['steps'].append(sh('yolo', [os.path.join(S, 'yolo', 'run_all.py')]))
    if 'cls' not in a.skip:
        rep['steps'].append(sh('cls', [os.path.join(S, 'cls', 'run_all.py')]))
    if 'feat' not in a.skip:
        rep['steps'].append(sh('feat', [os.path.join(S, 'feat', 'run_all.py')]))
    rep['inference_seconds'] = round(time.time() - T0, 1)
    rep['steps'].append(sh('compare_all', [os.path.join('src', 'common', 'compare_cache.py'), '--all']))
    cmp = json.load(open(os.path.join(C.cache_dir('regen'), '_compare_all.json'), encoding='utf-8'))
    differ = [os.path.basename(c['regen']) for c in cmp if not (c['n_diff'] == 0 and c['same_shapes'])]
    rep['caches_value_different'] = differ
    rep['steps'].append(sh('chain_regen_all', [os.path.join('src', 'A_chain', 'run_chain.py'), '--mode', 'regen', '--tag', 'regen']))
    for fn in differ:   # 逐項歸因：只把這一個檔換回凍結版
        tag = 'regen_excl_' + fn.split('.')[0]
        rep['steps'].append(sh(tag, [os.path.join('src', 'A_chain', 'run_chain.py'), '--mode', 'regen', '--tag', tag],
                               env={'V151A_REGEN_EXCLUDE': fn}))
    if len(differ) > 1:
        rep['steps'].append(sh('regen_excl_all_different', [os.path.join('src', 'A_chain', 'run_chain.py'), '--mode', 'regen', '--tag', 'regen_excl_all_different'],
                               env={'V151A_REGEN_EXCLUDE': ','.join(differ)}))
    rep['total_seconds'] = round(time.time() - T0, 1)
    json.dump(rep, open(os.path.join(C.OUT, 'B_report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
