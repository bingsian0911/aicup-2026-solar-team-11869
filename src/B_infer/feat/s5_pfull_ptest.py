# -*- coding: utf-8 -*-
r"""Ptest.pkl（v140a SPLITOV 第二成員）。兩段：
 (a) GPU：P_full（yolo11s-obb，PVIS 混訓）推論 696 張測試 EO：imgsz 1280、conf 0.05、iou 0.7、max_det 300
     （原 05_實驗\cmd85\R6\Fable\PVIS\fuse\infer_p.py）→ out\B_work\feat\P_full.pkl（格式同原檔）。
 (b) CPU：conf ≥ 0.25、去掉非 crack 框中與 v139a 同張 crack 框 IoU ≥ 0.5 者、A2 三種子精修（兩框架平均、安全退回、R0）
     （原 fuse\cand_p.py 的 p_side；w6lib.iou_mat／refine；p44hp\hp.py；p26q\p26q.py）→ out\B_regen_cache\Ptest.pkl。
改動：只改路徑；info 欄（原 P_full.json 內容）改寫本次的權重／pkl SHA 與時間。數值設定逐字不變。
用法：python s5_pfull_ptest.py"""
import os, sys, json, time, pickle, hashlib
import numpy as np
import paths
import lib
import cv2
import shapely

os.environ['YOLO_CONFIG_DIR'] = os.path.join(paths.WORK, 'yolo_cfg'); os.environ['YOLO_OFFLINE'] = 'true'; os.environ['YOLO_AUTOINSTALL'] = 'false'
RAW = os.path.join(paths.WORK, 'P_full.pkl')
CONF = 0.25


def infer_raw():
    import torch, ultralytics
    from ultralytics import YOLO
    import bench
    assert ultralytics.__version__ == '8.4.201'
    sub = lib.load_json(paths.V139A)
    keys = [k for k in sub if '/EO/' in k]
    assert len(keys) == 696
    model = YOLO(paths.P_FULL_W); res = {}
    with bench.GpuRun('P_full_test_eo', n_images=len(keys)) as g:
        for n, k in enumerate(keys):
            fid = os.path.basename(k)[:-4]
            img = lib.imread(os.path.join(lib.C.DATA, 'test', 'EO', 'image', fid + '.jpg'))
            r = model.predict(img, imgsz=1280, conf=0.05, iou=0.7, max_det=300, device=0, verbose=False, save=False)[0]
            boxes = []
            if r.obb is not None and len(r.obb):
                P = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32); Cf = r.obb.conf.cpu().numpy(); K = r.obb.cls.cpu().numpy().astype(int)
                boxes = [(model.names[c], float(cf), p) for p, cf, c in zip(P, Cf, K)]
            res[fid] = {'aff': np.float32([1, 1]), 'off': np.float32([0, 0]), 'o': boxes, 'hw': img.shape[:2]}
        g.extra = dict(imgsz=1280, conf=0.05, iou=0.7, max_det=300, n_boxes=sum(len(v['o']) for v in res.values()))
    with open(RAW + '.tmp', 'wb') as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(RAW + '.tmp', RAW)
    info = dict(weights=os.path.relpath(paths.P_FULL_W, lib.C.PKG), weights_sha256=lib.sha256(paths.P_FULL_W), pkl_sha256=lib.sha256(RAW),
                n_img=len(res), n_boxes=sum(len(v['o']) for v in res.values()), imgsz=1280, conf=0.05, iou=0.7, max_det=300,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0), finished=time.strftime('%F %T'))
    json.dump(info, open(RAW[:-4] + '.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return info


# ---- w6lib（05_實驗\cmd85\W6\w6lib.py）----
def iou_mat(A, B):
    if not len(A) or not len(B):
        return np.zeros((len(A), len(B)))
    pa = shapely.make_valid(shapely.polygons(np.asarray(A, float)))
    pb = shapely.make_valid(shapely.polygons(np.asarray(B, float)))
    inter = shapely.area(shapely.intersection(pa[:, None], pb[None, :]))
    uni = shapely.area(pa)[:, None] + shapely.area(pb)[None, :] - inter
    return np.where(uni > 0, inter / np.maximum(uni, 1e-12), 0.0)


_REF = {}


def refine_a2(canvas, quads):
    import torch
    import hp
    if 'a2' not in _REF:
        _REF['a2'] = hp.make_ens(paths.A2_W).eval()
    if not len(quads):
        return []
    objs = [{"label": "solar_panel", "points": np.asarray(q, float).tolist(), "conf": 1.0} for q in quads]
    core = hp.tta_core(_REF['a2'], canvas, objs, torch.device("cpu"), hp.crop_roi_fixed)
    ref = hp.apply_rule(objs, core, "R0")
    return [np.asarray(o["points"], float) for o in ref]


def p_side(info, out):
    t0 = time.time()
    sub = lib.load_json(paths.V139A)
    eo_keys = [k for k in sub if '/EO/' in k]
    I = pickle.load(open(RAW, 'rb'))
    res = {}
    for n, k in enumerate(eo_keys):
        fid = os.path.basename(k)[:-4]
        bx = [b for b in I[fid]['o'] if b[1] >= CONF]
        pan = [(float(c), np.asarray(p, float)) for l, c, p in bx if l != 'crack']
        cr = [np.asarray(o['points'], float) for o in sub[k] if o['label'] == 'crack']
        if cr and pan:
            Im = iou_mat([p for _, p in pan], cr)
            pan = [x for x, row in zip(pan, Im) if row.max() < 0.5]
        a2 = []
        if pan:
            img = lib.imread(os.path.join(lib.C.DATA, 'test', 'EO', 'image', fid + '.jpg'))
            a2 = refine_a2(img, [p for _, p in pan]); del img
        res[k] = [(c, np.asarray(q, float)) for (c, _), q in zip(pan, a2)]
    pickle.dump(dict(res=res, info=info), open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
    return dict(seconds=round(time.time() - t0, 1), n_images=len(eo_keys), n_boxes=sum(len(v) for v in res.values()), device='cpu')


def run():
    info = infer_raw()
    print('[P_full raw]', info, flush=True)
    out = os.path.join(paths.REGEN, 'Ptest.pkl')
    m = p_side(info, out)
    m['peak_rss_MB'] = paths.peak_rss_mb()
    print('[Ptest A2]', m, flush=True)
    return dict(name='Ptest', raw=info, a2=m)


if __name__ == '__main__':
    run()
