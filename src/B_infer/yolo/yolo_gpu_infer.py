# -*- coding: utf-8 -*-
"""Recompute infrared detector scores from the supplied weights."""
import os, sys, json, csv, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as PA  # noqa: E402
lib = PA.lib; C = PA.C
for k, s in (('YOLO_CONFIG_DIR', 'settings'), ('MPLCONFIGDIR', 'mpl')):
    os.environ[k] = os.path.join(PA.WORK, s); os.makedirs(os.environ[k], exist_ok=True)
os.environ['YOLO_OFFLINE'] = 'true'
import numpy as np, cv2  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import bench  # noqa: E402  （src\common 已由 paths 加入 sys.path）
from ultralytics import YOLO  # noqa: E402


METRICS_DIR = None   # None＝out\B_regen_cache\_metrics；D 重訓後的推論改寫到 out\D_train\<模型>\_metrics

# ---------------- 共用 ----------------
def det_to_r0(quads, res):
    d = res.obb
    if d is None or len(d) == 0:
        return np.zeros(len(quads), np.float32)
    xywhr = d.xywhr.cpu().numpy(); conf = d.conf.cpu().numpy()
    det = np.column_stack([xywhr[:, 0], xywhr[:, 1], np.zeros((len(conf), 3)), conf])
    return lib.r0_score(quads, det).astype(np.float32)


def det_to_r0_cls(quads, res, target_cls=1):
    d = res.obb
    if d is None or len(d) == 0:
        return np.zeros(len(quads), np.float32)
    cls_arr = d.cls.cpu().numpy().astype(int); m = (cls_arr == target_cls)
    if not m.any():
        return np.zeros(len(quads), np.float32)
    xywhr = d.xywhr.cpu().numpy()[m]; conf = d.conf.cpu().numpy()[m]
    det = np.column_stack([xywhr[:, 0], xywhr[:, 1], np.zeros((len(conf), 3)), conf])
    return lib.r0_score(quads, det).astype(np.float32)


def flip_quads(quads, W, H, mode):
    if mode == 'o': return quads
    out = []
    for q in quads:
        qq = q.copy()
        if mode == 'h': qq[:, 0] = (W - 1) - qq[:, 0]
        elif mode == 'v': qq[:, 1] = (H - 1) - qq[:, 1]
        out.append(qq)
    return out


def flip_img(im, mode):
    if mode == 'o': return im
    if mode == 'h': return cv2.flip(im, 1)
    if mode == 'v': return cv2.flip(im, 0)
    raise ValueError(mode)


# ---------------- W4 調色盤（05_實驗\cmd85\W4\w4lib.py 逐字） ----------------
def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


class Palette:
    def __init__(self, curve, T):
        self.curve = np.asarray(curve, np.float64); self.T = np.asarray(T, np.float64); self.tree = cKDTree(self.curve)

    def query(self, bgr):
        flat = bgr.reshape(-1, 3).astype(np.float64)
        d, j = self.tree.query(flat, workers=1)
        return self.T[j].reshape(bgr.shape[:2]), d.reshape(bgr.shape[:2])

    def to_T8(self, bgr):
        if not is_color(bgr):
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        t, _ = self.query(bgr)
        t8 = np.maximum(np.round(t * 255), 9).astype(np.uint8)
        t8[bgr.max(2) <= 12] = 0
        return cv2.merge([t8, t8, t8])


def palette_target():
    z = np.load(PA.FROZEN_LUT)
    return Palette(z['target_curve'], np.linspace(0, 1, 1024))


def test_pseudo_inputs():
    k0 = PA.test_pseudo_keys(); v87 = PA.v87f()
    qlist = [[lib.quad4(o['points']) for o in v87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in k0]
    return k0, qlist


# ---------------- gray ----------------
def run_b5_on_list(imgs, quads_list, tag, batch_size=8):
    tot = sum(len(q) for q in quads_list); acc = np.zeros(tot, np.float64)
    for nm, wp in PA.B5_WEIGHTS.items():
        with bench.GpuRun(f'b5_{nm}_{tag}', n_images=len(imgs)) as g:
            g.extra.update(weights=os.path.relpath(wp, C.PKG), imgsz=1280, half=True, batch=batch_size)
            model = YOLO(wp); cur = []
            for s in range(0, len(imgs), batch_size):
                rs = model.predict(imgs[s:s + batch_size], imgsz=1280, conf=0.02, iou=0.7, max_det=300, device=0, half=True, verbose=False, save=False)
                for j, r in enumerate(rs):
                    cur.append(det_to_r0(quads_list[s + j], r))
            arr = np.concatenate(cur); assert len(arr) == tot
            del model
        import torch; torch.cuda.empty_cache()
        acc += arr
    return (acc / len(PA.B5_WEIGHTS)).astype(np.float32)


def cmd_gray():
    old = np.load(PA.FROZEN_GRAY_SCAN, allow_pickle=True)
    gmap = {r['frame_id']: r['group'] for r in csv.DictReader(open(os.path.join(C.DATA, 'train_groups.csv'), encoding='utf-8'))}
    lbl = os.path.join(C.DATA, 'train', 'IR', 'label'); imd = os.path.join(C.DATA, 'train', 'IR', 'image')
    tr_imgs, tr_quads, tr_g, tr_y = [], [], [], []
    for fn in sorted(f for f in os.listdir(lbl) if f.endswith('.json')):
        fid = fn[:-5]
        ann = lib.load_json(os.path.join(lbl, fn))
        shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
        if not shapes: continue
        g = lib.imread(os.path.join(imd, fid + '.jpg'), cv2.IMREAD_GRAYSCALE)
        tr_imgs.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)); tr_quads.append([lib.quad4(s['points']) for s in shapes])
        tr_g.extend([gmap.get(fid, 'UNK')] * len(shapes)); tr_y.extend([s['label'] == 'hotspot' for s in shapes])
    tr_g = np.array(tr_g); tr_y = np.array(tr_y)
    assert sum(len(q) for q in tr_quads) == len(old['tr_y'])
    print('train IR images', len(tr_imgs), 'modules', len(tr_y), '| tr_y(label==hotspot) equals frozen tr_y:', bool(np.array_equal(tr_y.astype(old['tr_y'].dtype), old['tr_y'])), flush=True)
    tr_b5 = run_b5_on_list(tr_imgs, tr_quads, 'train_ir_gray')
    k_pseudo = set(PA.test_pseudo_keys())
    v145b = lib.load_json(PA.v145b_path())
    te_keys = sorted(k for k in v145b if '/IR/' in k and k not in k_pseudo)
    te_imgs, te_quads = [], []
    for k in te_keys:
        objs = [o for o in v145b[k] if o['label'] in ('solar_panel', 'hotspot')]
        if not objs: continue
        g = lib.imread(os.path.join(C.DATA, *k.split('/')), cv2.IMREAD_GRAYSCALE)
        te_imgs.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)); te_quads.append([lib.quad4(o['points']) for o in objs])
    assert sum(len(q) for q in te_quads) == len(old['te_w5'])
    print('test gray IR images', len(te_imgs), 'modules', sum(len(q) for q in te_quads), flush=True)
    te_b5 = run_b5_on_list(te_imgs, te_quads, 'test_gray')
    np.savez(os.path.join(PA.REGEN, 'gray_b5_w5.npz'), tr_y=old['tr_y'], tr_b5=tr_b5, tr_w5=old['tr_w5'], tr_hm=old['tr_hm'], tr_g=tr_g,
             te_b5=te_b5, te_w5=old['te_w5'], te_hm=old['te_hm'], te_cur=old['te_cur'])
    for k, a in (('tr_b5', tr_b5), ('te_b5', te_b5), ('tr_g', tr_g)):
        b = old[k]
        if a.dtype.kind in 'fc':
            print(k, 'n', a.size, 'ndiff', int((a != b).sum()), 'maxabs', float(np.abs(a.astype(np.float64) - b).max()), flush=True)
        else:
            print(k, 'n', a.size, 'equal', bool(np.array_equal(a, b)), flush=True)


# ---------------- ext1280 ----------------
def cmd_ext1280():
    old = pickle.load(open(os.path.join(C.F_CACHE, 'ext_hsd_test_dets_1280.pkl'), 'rb'))
    keys = sorted(old)
    imgs = [cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(C.DATA, *k.split('/')), np.uint8), 0), cv2.COLOR_GRAY2BGR) for k in keys]
    new = {}
    with bench.GpuRun('ext_hsd_1280_test_ir', n_images=len(keys)) as g:
        g.extra.update(weights=os.path.relpath(PA.EXT_HSD, C.PKG), imgsz=1280, half=False, batch=1)
        m = YOLO(PA.EXT_HSD)
        for k, im in zip(keys, imgs):
            r = m.predict(im, imgsz=1280, conf=0.02, verbose=False, device=0)[0]
            det = np.zeros((0, 6))
            if r.obb is not None and len(r.obb):
                det = np.concatenate([r.obb.xywhr.cpu().numpy(), r.obb.conf.cpu().numpy()[:, None]], 1)
            new[k] = det
    pickle.dump(new, open(os.path.join(PA.REGEN, 'ext_hsd_test_dets_1280.pkl'), 'wb'))
    # 原 repro_dets1280.py 的配對比對（中心距 ≤3 px）
    nd = tot_o = tot_n = unm_o = unm_n = 0; mx = np.zeros(6); cd = []
    for k in old:
        O, N = np.asarray(old[k]).reshape(-1, 6), np.asarray(new[k]).reshape(-1, 6)
        tot_o += len(O); tot_n += len(N); nd += int(len(O) != len(N)); used = set()
        for o in O:
            if not len(N): unm_o += 1; continue
            d = np.hypot(N[:, 0] - o[0], N[:, 1] - o[1]) + 100 * np.array([j in used for j in range(len(N))])
            j = int(np.argmin(d))
            if d[j] > 3: unm_o += 1; continue
            used.add(j); mx = np.maximum(mx, np.abs(N[j] - o)); cd.append(abs(N[j, 5] - o[5]))
        unm_n += len(N) - len(used)
    print('ext1280 images', len(old), 'boxes old', tot_o, 'new', tot_n, 'images with different count', nd, 'unmatched old', unm_o, 'new', unm_n, flush=True)
    print('matched max abs diff (cx,cy,w,h,angle,conf):', np.round(mx, 5).tolist(), flush=True)
    # 對下游的影響：v145b 模組的 R0 分數
    s = lib.load_json(PA.v145b_path()); a, b = [], []
    for k in sorted(old):
        q = [o['points'] for o in s.get(k, []) if o['label'] in ('solar_panel', 'hotspot')]
        if not q: continue
        a.append(lib.r0_score(q, np.asarray(old[k]).reshape(-1, 6))); b.append(lib.r0_score(q, np.asarray(new[k]).reshape(-1, 6)))
    a, b = np.concatenate(a), np.concatenate(b); d = np.abs(a - b)
    print('v145b module R0: n', len(a), 'n_diff', int((d > 0).sum()), 'max_abs', float(d.max()), 'n>0.01', int((d > 0.01).sum()),
          'flips@0.5', int(((a >= 0.5) != (b >= 0.5)).sum()), flush=True)


# ---------------- vlm (b5_vlm_s0 / w4m_vlm_s0) ----------------
def predict_3tta(model, imgs, qlist, batch_size=8, half=True):
    res = {}
    for view in ('o', 'h', 'v'):
        v_imgs = [flip_img(im, view) for im in imgs]
        v_qs = [flip_quads(qs, im.shape[1], im.shape[0], view) for im, qs in zip(imgs, qlist)]
        out = []
        for s in range(0, len(v_imgs), batch_size):
            rs = model.predict(v_imgs[s:s + batch_size], imgsz=1280, conf=0.01, iou=0.7, max_det=300, device=0, half=half, verbose=False, save=False)
            for j, r in enumerate(rs):
                out.append(det_to_r0(v_qs[s + j], r))
        res[view] = np.concatenate(out).astype(np.float32)
    return res


def cmd_vlm(jobs=None, outdir=None, metric_suffix=''):
    k0, qlist = test_pseudo_inputs()
    outdir = outdir or PA.REGEN
    for name, wp, arm in (jobs or (('w4m_vlm_s0', PA.W4M_VLM, 'T'), ('b5_vlm_s0', PA.B5_VLM, 'G'))):
        pal = palette_target() if arm == 'T' else None
        imgs = []
        for k in k0:
            bgr = lib.imread(os.path.join(C.DATA, *k.split('/')), cv2.IMREAD_COLOR)
            if arm == 'T':
                imgs.append(pal.to_T8(bgr))
            else:
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); imgs.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        with bench.GpuRun(f'{name}_test_pseudo_tta3{metric_suffix}', n_images=len(k0), outdir=METRICS_DIR) as g:
            g.extra.update(weights=os.path.relpath(wp, C.PKG), imgsz=1280, half=True, batch=8, views=3, note='影像前處理（T 臂調色盤反解）不計入')
            model = YOLO(wp)
            rv = predict_3tta(model, imgs, qlist)
            del model
        import torch; torch.cuda.empty_cache()
        np.savez_compressed(os.path.join(outdir, f'{name}_test_pseudo_tta3.npz'), **rv)


# ---------------- offrgb ----------------
def cmd_offrgb(weights=None, outdir=None, metric_suffix=''):
    k0, qlist = test_pseudo_inputs()
    weights = weights or PA.OFF_RGB; outdir = outdir or PA.REGEN
    imgs = [lib.imread(os.path.join(C.DATA, *k.split('/')), cv2.IMREAD_COLOR) for k in k0]
    tag = 'off_rgb_yolo11m_s0'
    with bench.GpuRun(f'{tag}_test_pseudo_rgb_tta3{metric_suffix}', n_images=len(k0), outdir=METRICS_DIR) as g:
        g.extra.update(weights=os.path.relpath(weights, C.PKG), imgsz=1024, half=False, batch=8, views=3)
        model = YOLO(weights); res = {}
        for view in ('o', 'h', 'v'):
            v_imgs = [flip_img(im, view) for im in imgs]
            v_qs = [flip_quads(qs, im.shape[1], im.shape[0], view) for im, qs in zip(imgs, qlist)]
            out = []
            for s in range(0, len(v_imgs), 8):
                rs = model.predict(v_imgs[s:s + 8], imgsz=1024, conf=0.005, iou=0.65, max_det=400, device=0, verbose=False, save=False)
                for j, r in enumerate(rs):
                    out.append(det_to_r0_cls(v_qs[s + j], r, target_cls=1))
            res[view] = np.concatenate(out).astype(np.float32)
    np.savez_compressed(os.path.join(outdir, f'{tag}_test_pseudo_rgb_tta3.npz'), **res)


if __name__ == '__main__':
    a = sys.argv[1]
    for c in (('gray', 'ext1280', 'vlm', 'offrgb') if a == 'all' else (a,)):
        t = time.time(); {'gray': cmd_gray, 'ext1280': cmd_ext1280, 'vlm': cmd_vlm, 'offrgb': cmd_offrgb}[c](); print('[step]', c, round(time.time() - t, 1), 's', flush=True)
