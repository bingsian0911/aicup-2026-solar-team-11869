# -*- coding: utf-8 -*-
r"""D：YOLO 族群的重訓（本機 RTX 3060），訓練後以 B 步驟同一推論程式算測試分數，與原快取比對。
子命令：
  build_offrgb_ds   重建 OFF_RGB 訓練集（官方訓練 IR G01–G04 → offG／offT／offA 三種渲染＋600 張 2×2／3×3 拼貼，共 3,039 張）
                    原程式 05_實驗\cmd85\R20_OFFICIAL_RELABEL\build_official_pseudogen_yolo.py ＋ add_multiscale_tiles_to_ds.py
                    改動：路徑；cv2.imread/imwrite 改 imdecode/imencode（路徑含中文）；移除「真實測試影像對照圖」sample_pseudogen_check.png 的產生。
                    輸出 train_data\ds_off_rgb_yolo\（並與歸檔原資料集逐檔比對 SHA，結果寫 out\D_train\off_rgb_yolo11m_s0\ds_compare.json）
  off_rgb           OFF_RGB_YOLO11m_s0：yolo11m-obb.pt 起點，imgsz 1024、AdamW lr0 8e-4、lrf 0.02、mosaic 0、16 epochs、batch 4、seed 0、
                    deterministic、AMP、val=False（原程式 train_and_eval_off_rgb_yolo.py；原實測 3,199.5 s）
  b5_vlm            b5_vlm_s0：B5 臂 1 last.pt 起點，ds2_vlm_G，imgsz 1280、AdamW lr0 3e-4、lrf 0.05、mosaic 0.8、close_mosaic 4、
                    12 epochs、batch 8、workers 6、seed 0、deterministic、AMP、val=False（原程式 train_yolo_vlm.py；原實測 1,333.0 s）
  w4m_vlm           w4m_vlm_s0：R19 W4-M w4m_s0 last.pt 起點，ds2_vlm_T，同上但 batch 4（原實測 2,986.7 s）
選項：--smoke  只跑 1 epoch、fraction 0.01（檢查能否啟動），輸出到 out\D_train\_smoke\
每個訓練結束後：用重訓權重跑與 B 相同的測試推論，寫 out\D_train\<模型>\<與凍結快取同名>.npz，並與凍結快取比對（compare.json）。
GPU 互斥與量測：本程式內部以 src\common\bench.GpuRun 取得 GPU 鎖並量測（訓練與重訓後推論各一段，寫 out\D_train\<模型>\_metrics\），不要再用 tools\gpu_exec.py 包（會互等）。"""
import os, sys, json, time, shutil, hashlib, argparse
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
import numpy as np, cv2  # noqa: E402
from pathlib import Path  # noqa: E402

DS_OFF = Path(PA.TRAIN_DATA) / 'ds_off_rgb_yolo'
ARCHIVE_DS_OFF = Path(C.PKG).parents[1] / '05_實驗' / 'cmd85' / 'R21_OFFICIAL_JOINT' / 'ds_off_rgb_yolo'   # 只讀，比對用


def imwrite_jpg(p, im):
    ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok
    buf.tofile(str(p))


# ---------------- OFF_RGB 資料集 ----------------
def load_target_curve():
    z = np.load(PA.FROZEN_LUT)
    return np.clip(np.rint(z['target_curve']), 0, 255).astype(np.uint8)


def render_with_curve(gray, curve, lo_pct=1.0, hi_pct=99.6, gamma=1.0, shift=0.0):
    nz = gray > 5
    out = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    if not nz.any():
        return out
    vals = gray[nz].astype(np.float32)
    lo = float(np.percentile(vals, lo_pct)); hi = float(np.percentile(vals, hi_pct))
    if hi <= lo + 2.0:
        hi = lo + 20.0
    u = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        u = np.power(u, gamma)
    u = np.clip(u + shift, 0.0, 1.0)
    idx = np.clip(np.rint(u * (len(curve) - 1)).astype(np.int32), 0, len(curve) - 1)
    out[nz] = curve[idx]
    return out


def quad4_from_pts(pts):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    if len(pts) == 4:
        return pts
    return cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)


def shapes_to_yolo_obb_lines(shapes, W, H):
    lines = []
    for s in shapes:
        lbl = s['label']
        if lbl == 'solar_panel': cls = 0
        elif lbl == 'hotspot': cls = 1
        else: continue
        q = quad4_from_pts(s['points'])
        xs = np.clip(q[:, 0] / W, 0.0, 1.0); ys = np.clip(q[:, 1] / H, 0.0, 1.0)
        lines.append(f"{cls} " + ' '.join(f"{xs[i]:.6f} {ys[i]:.6f}" for i in range(4)))
    return '\n'.join(lines) + ('\n' if lines else '')


def build_offrgb_ds():
    t0 = time.time(); OUT_DS = DS_OFF
    curve = load_target_curve()
    tr_img_dir = Path(C.DATA) / 'train' / 'IR' / 'image'; tr_lbl_dir = Path(C.DATA) / 'train' / 'IR' / 'label'
    id2g = {}
    for ln in (Path(C.DATA) / 'train_groups.csv').read_text(encoding='utf-8-sig').splitlines()[1:]:
        p = ln.strip().split(',')
        if len(p) >= 2: id2g[p[0].strip()] = p[1].strip()
    for split in ('train', 'val'):
        (OUT_DS / 'images' / split).mkdir(parents=True, exist_ok=True); (OUT_DS / 'labels' / split).mkdir(parents=True, exist_ok=True)
    lfs = [lf for lf in sorted(tr_lbl_dir.glob('*.json')) if id2g.get(lf.stem) in ('G01', 'G02', 'G03', 'G04')]
    rng = np.random.default_rng(20261203); n_imgs = n_pan = n_hot = 0
    for idx_i, lf in enumerate(lfs):
        ann = json.load(open(lf, encoding='utf-8'))
        shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
        if not shapes: continue
        gray = cv2.imdecode(np.fromfile(str(tr_img_dir / f'{lf.stem}.jpg'), np.uint8), cv2.IMREAD_GRAYSCALE)
        H, W = gray.shape[:2]
        lbl_txt = shapes_to_yolo_obb_lines(shapes, W, H)
        np_i = sum(s['label'] == 'solar_panel' for s in shapes); nh_i = sum(s['label'] == 'hotspot' for s in shapes)
        im_g = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        im_t = render_with_curve(gray, curve, lo_pct=1.0, hi_pct=99.6, gamma=1.0, shift=0.0)
        if rng.random() < 0.75:
            im_a = render_with_curve(gray, curve, lo_pct=float(rng.uniform(0.5, 4.0)), hi_pct=float(rng.uniform(98.5, 99.9)),
                                     gamma=float(rng.uniform(0.78, 1.28)), shift=float(rng.uniform(-0.08, 0.08)))
        else:
            nz = gray > 5
            im_a = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO); im_a[~nz] = 0
        for pfx, im in [('offG', im_g), ('offT', im_t), ('offA', im_a)]:
            stem = f"{pfx}_{lf.stem}"
            imwrite_jpg(OUT_DS / 'images/train' / f'{stem}.jpg', im)
            (OUT_DS / 'labels/train' / f'{stem}.txt').write_text(lbl_txt, encoding='utf-8')
            n_imgs += 1; n_pan += np_i; n_hot += nh_i
            if idx_i < 20 and pfx == 'offT':
                imwrite_jpg(OUT_DS / 'images/val' / f'{stem}.jpg', im)
                (OUT_DS / 'labels/val' / f'{stem}.txt').write_text(lbl_txt, encoding='utf-8')
    print(f'pseudogen: {n_imgs} imgs ({n_pan} solar_panel, {n_hot} hotspot) {time.time()-t0:.1f}s', flush=True)
    # ---- add_multiscale_tiles_to_ds
    def load_lbl(p):
        out = []
        for ln in [ln.strip() for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]:
            ps = ln.split(); out.append((int(ps[0]), np.array([float(x) for x in ps[1:9]], dtype=np.float32).reshape(4, 2)))
        return out
    DS = OUT_DS
    offT_imgs = sorted((DS / 'images/train').glob('offT_*.jpg'))
    pos_imgs = []
    for p in offT_imgs:
        lbl = load_lbl(DS / 'labels/train' / f'{p.stem}.txt')
        if any(c == 1 for c, _ in lbl): pos_imgs.append((p, lbl))
    all_imgs = [(p, load_lbl(DS / 'labels/train' / f'{p.stem}.txt')) for p in offT_imgs]
    rng = np.random.default_rng(20261203); W, H = 640, 512
    for idx in range(600):
        grid_n = 2 if idx < 350 else 3
        cw, ch = W // grid_n, H // grid_n
        canvas = np.zeros((H, W, 3), dtype=np.uint8); new_lines = []
        picks = [pos_imgs[int(rng.integers(0, len(pos_imgs)))]]
        for _ in range(grid_n * grid_n - 1):
            src_pool = pos_imgs if rng.random() < 0.65 else all_imgs
            picks.append(src_pool[int(rng.integers(0, len(src_pool)))])
        rng.shuffle(picks)
        for ti, (ip, lbl) in enumerate(picks):
            r, c = divmod(ti, grid_n)
            im = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
            im_rs = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA)
            x0, y0 = c * cw, r * ch
            canvas[y0:y0 + ch, x0:x0 + cw] = im_rs
            for cls, pts in lbl:
                nx = np.clip((pts[:, 0] * cw + x0) / W, 0.0, 1.0); ny = np.clip((pts[:, 1] * ch + y0) / H, 0.0, 1.0)
                new_lines.append(f"{cls} " + ' '.join(f"{nx[k]:.6f} {ny[k]:.6f}" for k in range(4)))
        stem = f"offTile{grid_n}_{idx:04d}"
        imwrite_jpg(DS / 'images/train' / f'{stem}.jpg', canvas)
        (DS / 'labels/train' / f'{stem}.txt').write_text('\n'.join(new_lines) + '\n', encoding='utf-8')
    print(f'tiles added; total {time.time()-t0:.1f}s', flush=True)
    # ---- 與歸檔原資料集逐檔比對
    res = dict(n_new=0, n_archive=0, same=0, diff=0, only_new=0, only_archive=0, diff_examples=[])
    if ARCHIVE_DS_OFF.exists():
        def files(root):
            return {str(p.relative_to(root)).replace('\\', '/'): p for p in root.rglob('*') if p.is_file() and p.suffix in ('.jpg', '.txt')}
        A, B = files(DS), files(ARCHIVE_DS_OFF)
        res['n_new'], res['n_archive'] = len(A), len(B)
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        for k in sorted(set(A) | set(B)):
            if k not in B: res['only_new'] += 1
            elif k not in A: res['only_archive'] += 1
            elif h(A[k]) == h(B[k]): res['same'] += 1
            else:
                res['diff'] += 1
                if len(res['diff_examples']) < 10: res['diff_examples'].append(k)
    od = Path(PA.TRAIN_OUT) / 'off_rgb_yolo11m_s0'; od.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(od / 'ds_compare.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('dataset vs archive:', res, flush=True)


# ---------------- 訓練 ----------------
def data_yaml(ds_dir, names, out_dir):
    p = Path(out_dir) / 'data.yaml'
    p.write_text(f"path: {Path(ds_dir).as_posix()}\ntrain: images/train\nval: images/val\nnames:\n" + ''.join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding='utf-8')
    return str(p)


JOBS = {
    'off_rgb': dict(tag='off_rgb_yolo11m_s0', start=lambda: PA.YOLO11M_OBB_PRETRAINED, ds=lambda: DS_OFF, names=['solar_panel', 'hotspot'],
                    kw=dict(imgsz=1024, workers=4, optimizer='AdamW', lr0=8e-4, lrf=0.02, warmup_epochs=2.0,
                            hsv_h=0.015, hsv_s=0.25, hsv_v=0.30, degrees=10.0, flipud=0.5, fliplr=0.5,
                            mosaic=0.0, close_mosaic=0, translate=0.1, scale=0.5, erasing=0.2,
                            epochs=16, batch=4, nbs=64, patience=100, seed=0, deterministic=True, amp=True, val=False, plots=False, save_period=-1)),
    'b5_vlm': dict(tag='b5_vlm_s0', start=lambda: PA.B5_WEIGHTS['arm1'], ds=lambda: Path(PA.TRAIN_DATA) / 'ds2_vlm_G', names=['defect'],
                   kw=dict(imgsz=1280, workers=6, optimizer='AdamW', lr0=3e-4, lrf=0.05, warmup_epochs=1.5,
                           hsv_h=0.0, hsv_s=0.15, hsv_v=0.25, degrees=5.0, flipud=0.5, fliplr=0.5,
                           mosaic=0.8, close_mosaic=4, translate=0.1, scale=0.4, erasing=0.3,
                           epochs=12, batch=8, nbs=64, patience=100, seed=0, deterministic=True, amp=True, val=False, plots=False, save_period=-1)),
    'w4m_vlm': dict(tag='w4m_vlm_s0', start=lambda: os.path.join(PA.W, 'w4m_s0_last.pt'), ds=lambda: Path(PA.TRAIN_DATA) / 'ds2_vlm_T', names=['defect'],
                    kw=dict(imgsz=1280, workers=6, optimizer='AdamW', lr0=3e-4, lrf=0.05, warmup_epochs=1.5,
                            hsv_h=0.0, hsv_s=0.15, hsv_v=0.25, degrees=5.0, flipud=0.5, fliplr=0.5,
                            mosaic=0.8, close_mosaic=4, translate=0.1, scale=0.4, erasing=0.3,
                            epochs=12, batch=4, nbs=64, patience=100, seed=0, deterministic=True, amp=True, val=False, plots=False, save_period=-1)),
}
ORIG_W = {'off_rgb': lambda: PA.OFF_RGB, 'b5_vlm': lambda: PA.B5_VLM, 'w4m_vlm': lambda: PA.W4M_VLM}


def train(job, smoke=False):
    from ultralytics import YOLO
    J = JOBS[job]; tag = J['tag']
    root = Path(PA.TRAIN_OUT) / ('_smoke' if smoke else '.')
    out = root / tag; out.mkdir(parents=True, exist_ok=True)
    kw = dict(J['kw'])
    if smoke:
        kw.update(epochs=1, fraction=0.01, workers=0)
    y = data_yaml(J['ds'](), J['names'], out)
    import bench
    t0 = time.time()
    with bench.GpuRun(tag + ('_smoke' if smoke else '') + '_train', outdir=str(out / '_metrics')) as g:   # GPU 鎖＋量測（訓練期間）
        g.extra.update(start=os.path.relpath(str(J['start']()), C.PKG), data=os.path.relpath(y, C.PKG), **{k: v for k, v in kw.items() if k in ('epochs', 'batch', 'imgsz', 'seed', 'fraction')})
        model = YOLO(str(J['start']()))
        model.train(data=y, device=0, project=str(root), name=tag, exist_ok=True, **kw)
        del model
    sec = time.time() - t0
    (out / 'DONE.txt').write_text(f"DONE {tag} in {sec:.1f}s\n", encoding='utf-8')
    print(f'=== DONE {tag} in {sec:.1f}s ===', flush=True)
    if smoke:
        return
    w_new = out / 'weights' / 'last.pt'
    info = dict(tag=tag, train_seconds=round(sec, 1), new_last_sha256=lib.sha256(str(w_new)), orig_last_sha256=lib.sha256(ORIG_W[job]()))
    info['weights_bit_identical'] = info['new_last_sha256'] == info['orig_last_sha256']
    # 測試推論（與 B 相同程式），與凍結快取比對
    import yolo_gpu_infer as G
    G.METRICS_DIR = str(out / '_metrics')
    if job == 'off_rgb':
        G.cmd_offrgb(weights=str(w_new), outdir=str(out), metric_suffix='_retrained')
        fn = 'off_rgb_yolo11m_s0_test_pseudo_rgb_tta3.npz'
    else:
        arm = 'G' if job == 'b5_vlm' else 'T'
        G.cmd_vlm(jobs=((tag, str(w_new), arm),), outdir=str(out), metric_suffix='_retrained')
        fn = f'{tag}_test_pseudo_tta3.npz'
    sys.path.insert(0, os.path.join(C.PKG, 'src', 'common'))
    import compare_cache
    info['test_cache_compare'] = compare_cache.compare(str(out / fn), os.path.join(C.F_CACHE, fn))
    a = lib.load_tta3(str(out / fn)); b = lib.load_tta3(os.path.join(C.F_CACHE, fn))
    info['tta3_mean'] = dict(max_abs=float(np.abs(a - b).max()), pearson=float(np.corrcoef(a, b)[0, 1]),
                             n_ge_0p01_new=int((a > 0.01).sum()), n_ge_0p01_orig=int((b > 0.01).sum()),
                             n_ge_0p05_new=int((a >= 0.05).sum()), n_ge_0p05_orig=int((b >= 0.05).sum()))
    json.dump(info, open(out / 'compare.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'build_offrgb_ds':
        build_offrgb_ds()
    else:
        train(a.cmd, smoke=a.smoke)
