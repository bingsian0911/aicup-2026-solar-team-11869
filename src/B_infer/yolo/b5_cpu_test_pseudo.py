# -*- coding: utf-8 -*-
r"""B5 單一種子在 200 張偽彩色測試影像上的局部框推論（CPU），並算 v87f 模組 R0 分數。
原程式：05_實驗\p72eval\eval_weights.py 的 (c) 段 ＋ 05_實驗\p46rh7\s2_infer.py（init／ext／test_job：CPU、torch 2 緒、
灰階解碼→GRAY2BGR、imgsz 1280、conf 0.02，存 xywhr+conf）＋ 05_實驗\e1cens\e1_eval.load_weight（'test' 段：s3_eval.score＝R0）。
改動：只改路徑；e1cens 快取只寫 'test' 段（外部開發尺 Plot_18／PV-HSD D46／kpst-T46 需外部資料，鏈 A 不使用）。
用法：python b5_cpu_test_pseudo.py <名稱 arm1|seed1..4> [程序數]"""
import os, sys, pickle, time
os.environ['CUDA_VISIBLE_DEVICES'] = ''      # 與原程式相同：CPU 推論
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as PA  # noqa: E402
lib = PA.lib; C = PA.C
for k, s in (('YOLO_CONFIG_DIR', 'settings'), ('MPLCONFIGDIR', 'mpl')):
    os.environ[k] = os.path.join(PA.WORK, s); os.makedirs(os.environ[k], exist_ok=True)
import numpy as np, cv2  # noqa: E402
from multiprocessing import Pool  # noqa: E402
M = {}


def init(w):
    import torch; torch.set_num_threads(2); cv2.setNumThreads(1)
    from ultralytics import YOLO
    M['ext'] = YOLO(w)


def ext(bgr):
    r = M['ext'].predict(bgr, imgsz=1280, conf=0.02, device='cpu', verbose=False, save=False)[0]
    if r.obb is None or len(r.obb) == 0: return np.zeros((0, 6), np.float32)
    return np.concatenate([r.obb.xywhr.cpu().numpy(), r.obb.conf.cpu().numpy()[:, None]], 1).astype(np.float32)


def test_job(k):
    g = cv2.imdecode(np.fromfile(os.path.join(C.DATA, *k.split('/')), np.uint8), 0)
    return k, ext(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))


def main():
    nm = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    w = os.environ.get('AICUP_B5_WEIGHTS') or PA.B5_WEIGHTS[nm]          # D 重訓後可指定新權重
    OUT = os.environ.get('AICUP_B5_OUTDIR') or PA.REGEN                  # 與輸出位置（預設 out\B_regen_cache）
    keys = PA.test_pseudo_keys()
    import json, psutil
    t0 = time.time()
    with Pool(nproc, initializer=init, initargs=(w,)) as pool:
        T = dict(pool.imap(test_job, keys, chunksize=2))
    sec = time.time() - t0
    md = os.path.join(OUT, '_metrics'); os.makedirs(md, exist_ok=True)
    m = dict(name=f'b5_{nm}_test_pseudo_cpu', seconds=round(sec, 2), n_images=len(keys), sec_per_image=round(sec / len(keys), 4),
             device='cpu', nproc=nproc, torch_threads_per_proc=2, logical_cpus=psutil.cpu_count(), weights=os.path.relpath(w, C.PKG),
             when=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(m, open(os.path.join(md, m['name'] + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[bench]', m, flush=True)
    det_p = os.path.join(PA.WORK if OUT == PA.REGEN else OUT, f'p72eval_{nm}_test_pseudo.pkl')
    pickle.dump(T, open(det_p, 'wb'))
    if nm == 'arm1':
        pickle.dump(T, open(os.path.join(OUT, 'b5_arm1_test_pseudo.pkl'), 'wb'))
    s87 = PA.v87f()
    test = {k: lib.r0_score([o['points'] for o in s87[k] if o['label'] in ('solar_panel', 'hotspot')], T[k]) for k in sorted(T)}
    pickle.dump({'test': test}, open(os.path.join(OUT, f'e1cens_{nm}.pkl'), 'wb'))
    print(nm, 'images', len(T), 'dets', sum(len(v) for v in T.values()), flush=True)


if __name__ == '__main__':
    main()
