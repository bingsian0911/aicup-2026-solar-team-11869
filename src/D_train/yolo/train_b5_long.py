# -*- coding: utf-8 -*-
r"""D（長時間，未在本次執行）：B5 五種子與其上游 R-H7 的重訓。參數逐字取自原程式，只改路徑；輸出 out\D_train\<名稱>\。
  rh7            05_實驗\codex_rh7\train.py：ext_hsd best.pt 起點，codex_rh7\ds（本包 train_data\rh7_ds），30 輪、imgsz 1280、batch 8、
                 AdamW lr0 0.002、seed 0（原實測 results.csv time 9,750.8 s，RTX 3060）
  b5 <seed>      seed 0 ＝ 05_實驗\p47inl\s2_train.py arm1（原 6,736.8 s，workers 4）；
                 seed 1/2 ＝ 05_實驗\p63ens\s2_train_seed.py（原 4,123.4／3,128.8 s，workers 2）；
                 seed 3/4 ＝ 05_實驗\p63ens\train_colab_seed.py（原在 Colab L4 上訓練，無 results.csv 留存於歸檔；workers=min(8,cpu)）。
                 皆為 R-H7 ft last.pt 起點、p47inl\ds（本包 train_data\b5_p47inl_ds，2,584 張訓練圖）、20 輪、imgsz 1280、batch 4、
                 AdamW lr0 0.001、lrf 0.01、close_mosaic 5、deterministic、AMP、val=False。
  --start-from-archive-rh7（預設）：B5 用凍結的 weights\yolo\rh7_ft_last.pt 為起點（與原始一致）；--start-from-new-rh7：接本包新訓練的 rh7。
完成後以 b5_cpu_test_pseudo.py 的同一推論設定（CPU）算 200 張測試分數並與凍結 e1cens_<種子>.pkl 比對。
GPU 互斥：內部用 bench.GpuRun。"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(PKG, 'src', 'B_infer', 'yolo'))
import paths as PA  # noqa: E402
lib = PA.lib; C = PA.C
for k, s in (('YOLO_CONFIG_DIR', 'settings'), ('MPLCONFIGDIR', 'mpl')):
    os.environ[k] = os.path.join(PA.WORK, s); os.makedirs(os.environ[k], exist_ok=True)
os.environ['WANDB_MODE'] = 'disabled'; os.environ['YOLO_AUTOINSTALL'] = 'false'; os.environ['YOLO_OFFLINE'] = 'true'
import shutil as _sh  # noqa: E402
_font = os.path.join(os.environ['YOLO_CONFIG_DIR'], 'Ultralytics', 'Arial.ttf')   # 預放字型，避免 Ultralytics 訓練時連網下載
if not os.path.exists(_font):
    os.makedirs(os.path.dirname(_font), exist_ok=True); _sh.copyfile(os.path.join(C.F_ASSET, 'ultralytics_Arial.ttf'), _font)
from pathlib import Path  # noqa: E402

COMMON = dict(imgsz=1280, device=0, optimizer='AdamW', lrf=0.01, hsv_h=0.0, hsv_s=0.2, hsv_v=0.3, degrees=5.0, flipud=0.5, fliplr=0.5,
              mosaic=1.0, translate=0.1, scale=0.5, erasing=0.4, patience=100, deterministic=True, amp=True, val=False, plots=False, save_period=-1)


def yaml_for(ds, out):
    p = Path(out) / 'data.yaml'; Path(out).mkdir(parents=True, exist_ok=True)
    p.write_text(f"path: {Path(ds).as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding='utf-8')
    return str(p)


def main():
    import bench
    from ultralytics import YOLO
    ap = argparse.ArgumentParser(); ap.add_argument('job', choices=['rh7', 'b5']); ap.add_argument('seed', nargs='?', type=int, default=0)
    ap.add_argument('--start-from-new-rh7', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    root = Path(PA.TRAIN_OUT) / ('_smoke' if a.smoke else '.')
    if a.job == 'rh7':
        name, start, ds = 'rh7_ft', PA.EXT_HSD, Path(PA.TRAIN_DATA) / 'rh7_ds'
        kw = dict(COMMON, epochs=30, batch=8, workers=6, lr0=0.002, warmup_epochs=3.0, close_mosaic=8, seed=0)
    else:
        name = 'b5_arm1_seed0' if a.seed == 0 else f'b5_seed{a.seed}'
        start = str(root / 'rh7_ft' / 'weights' / 'last.pt') if a.start_from_new_rh7 else os.path.join(PA.W, 'rh7_ft_last.pt')
        ds = Path(PA.TRAIN_DATA) / 'b5_p47inl_ds'
        workers = {0: 4, 1: 2, 2: 2}.get(a.seed, min(8, os.cpu_count() or 8))
        kw = dict(COMMON, epochs=20, batch=4, workers=workers, lr0=0.001, warmup_epochs=2.0, close_mosaic=5, seed=a.seed)
    if a.smoke:
        kw.update(epochs=1, fraction=0.01, workers=0)
    out = root / name
    y = yaml_for(ds, out)
    t0 = time.time()
    with bench.GpuRun(name + ('_smoke' if a.smoke else '') + '_train', outdir=str(out / '_metrics')) as g:
        g.extra.update(start=os.path.relpath(start, C.PKG), epochs=kw['epochs'], batch=kw['batch'], seed=kw['seed'])
        YOLO(str(start)).train(data=y, project=str(root), name=name, exist_ok=True, **kw)
    sec = time.time() - t0
    (out / 'DONE.txt').write_text(f'DONE {name} in {sec:.1f}s\n', encoding='utf-8')
    print(f'=== DONE {name} in {sec:.1f}s ===', flush=True)
    if a.smoke or a.job == 'rh7':
        return
    # 測試推論（CPU，與 B 相同）＋比對
    import subprocess
    w_new = str(out / 'weights' / 'last.pt')
    env = dict(os.environ, PYTHONUTF8='1', AICUP_B5_WEIGHTS=w_new, AICUP_B5_OUTDIR=str(out))
    nm = 'arm1' if a.seed == 0 else f'seed{a.seed}'
    subprocess.check_call([sys.executable, '-u', os.path.join(PKG, 'src', 'B_infer', 'yolo', 'b5_cpu_test_pseudo.py'), nm, '6'], env=env)
    import pickle, numpy as np
    k0 = PA.test_pseudo_keys()
    A = pickle.load(open(out / f'e1cens_{nm}.pkl', 'rb'))['test']; B = pickle.load(open(os.path.join(C.F_CACHE, f'e1cens_{nm}.pkl'), 'rb'))['test']
    x = np.concatenate([A[k] for k in k0]); z = np.concatenate([B[k] for k in k0])
    info = dict(name=name, train_seconds=round(sec, 1), weights_bit_identical=lib.sha256(w_new) == lib.sha256(PA.B5_WEIGHTS[nm]),
                n=int(len(x)), n_diff=int((x != z).sum()), max_abs=float(np.abs(x - z).max()), pearson=float(np.corrcoef(x, z)[0, 1]))
    json.dump(info, open(out / 'compare.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
