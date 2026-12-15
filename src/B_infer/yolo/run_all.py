# -*- coding: utf-8 -*-
r"""B（YOLO 偵測族群）一次重建全部測試端快取，寫 out\B_regen_cache\（檔名與 frozen\cache 相同），並逐檔與凍結快取比對。
依序：
  1. B5 五種子 × 200 張偽彩色測試（CPU，原設定）→ e1cens_{arm1,seed1..4}.pkl、b5_arm1_test_pseudo.pkl、b5_test.npy
  2. gray     → gray_b5_w5.npz（B5 五種子 GPU：官方訓練 IR＋測試灰階 IR）
  3. ext1280  → ext_hsd_test_dets_1280.pkl
  4. vlm      → b5_vlm_s0／w4m_vlm_s0 _test_pseudo_tta3.npz
  5. offrgb   → off_rgb_yolo11m_s0_test_pseudo_rgb_tta3.npz
前置：先跑過 src\A_chain\run_chain.py（灰階模組格取 out\A_frozen\v145b.json）。
用法：python src\B_infer\yolo\run_all.py [--nproc 6] [--only b5,gray,ext1280,vlm,offrgb]"""
import os, sys, json, pickle, subprocess, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as PA  # noqa: E402
lib = PA.lib; C = PA.C
import numpy as np  # noqa: E402

FILES = ['b5_arm1_test_pseudo.pkl'] + [f'e1cens_{n}.pkl' for n in PA.B5_WEIGHTS] + [
    'b5_test.npy', 'gray_b5_w5.npz', 'ext_hsd_test_dets_1280.pkl',
    'b5_vlm_s0_test_pseudo_tta3.npz', 'w4m_vlm_s0_test_pseudo_tta3.npz', 'off_rgb_yolo11m_s0_test_pseudo_rgb_tta3.npz']


def run(args):
    print('>>', ' '.join(args), flush=True)
    r = subprocess.call([sys.executable, '-u'] + args, env=dict(os.environ, PYTHONUTF8='1'))
    assert r == 0, args


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--nproc', type=int, default=6); ap.add_argument('--only', default='b5,gray,ext1280,vlm,offrgb')
    a = ap.parse_args(); only = a.only.split(','); T0 = time.time()
    if 'b5' in only:
        for nm in PA.B5_WEIGHTS:
            run([os.path.join(HERE, 'b5_cpu_test_pseudo.py'), nm, str(a.nproc)])
        k0 = PA.test_pseudo_keys()
        T = [pickle.load(open(os.path.join(PA.REGEN, f'e1cens_{nm}.pkl'), 'rb'))['test'] for nm in PA.B5_WEIGHTS]
        m = np.concatenate([np.mean([t[k] for t in T], 0) for k in k0])
        np.save(os.path.join(PA.REGEN, 'b5_test.npy'), m.astype(np.float32))   # 凍結檔為 float32
    for c in ('gray', 'ext1280', 'vlm', 'offrgb'):
        if c in only:
            run([os.path.join(HERE, 'yolo_gpu_infer.py'), c])
    sys.path.insert(0, os.path.join(C.PKG, 'src', 'common'))
    import compare_cache
    rep = []
    for fn in FILES:
        f = os.path.join(PA.REGEN, fn)
        if os.path.exists(f):
            r = compare_cache.compare(f, os.path.join(C.F_CACHE, fn))
            rep.append(dict(file=fn, sha_equal=r['sha_equal'], n_values=r['n_values'], n_diff=r['n_diff'], max_abs_diff=r['max_abs_diff'], same_shapes=r['same_shapes']))
            print(rep[-1], flush=True)
    json.dump(dict(total_seconds=round(time.time() - T0, 1), compare=rep), open(os.path.join(PA.REGEN, '_compare_yolo.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('total', round(time.time() - T0, 1), 's')


if __name__ == '__main__':
    main()
