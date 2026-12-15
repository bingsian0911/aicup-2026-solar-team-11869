# -*- coding: utf-8 -*-
r"""HGB5 測試分數 offT_rgb42_trees_test_pseudo.npz（te_hgb、te_rf、te_et、te_tree）。三段：
 (a) offT 渲染：官方訓練 IR G01–G04（有 panel／hotspot 標註者 813 張）以 frozen_lut target_curve＋1–99.6 百分位拉伸上色，
     cv2 JPEG 品質 95 編碼（原 build_official_pseudogen_yolo.py 的 offT 分支；offG／offA 與 YOLO 標籤不在此）。
 (b) 42 維特徵 official_offT_rgb42_cache.npz（原 train_official_rgb_wh_teacher_logo4.py 的特徵段）：
     訓練＝(a) 的 offT 圖；測試＝200 張測試偽彩色原圖、v87f 模組格。
 (c) 樹模型（原 train_offT_tree_ensemble.py）：HGB 5 個 random_state 的 logit 平均（te_hgb＝MEGA_A 用的 HGB5）、RF-400、ET-400；
     另跑 LOGO-4（HGB 3 種子、RF、ET）只印 AP／bestF1。
改動：只改路徑；JPEG 改 cv2.imencode 寫到 out\B_work\feat\offT（與原 cv2.imwrite 同一編碼器、同參數）。
用法：python s3_offT_rgb42_hgb5.py"""
import os, sys, json, time, csv
import numpy as np
import cv2
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score
import paths
import lib
from lib import logit, zscore
from phys import load_target_curve, render_with_curve, extract_rgb_wh_36

OFFT_DIR = os.path.join(paths.WORK, 'offT')
FEAT_OUT = os.path.join(paths.WORK, 'official_offT_rgb42_cache.npz')


def id2group():
    with open(paths.TRAIN_GROUPS, encoding='utf-8-sig') as f:
        lines = f.read().splitlines()
    return {ln.split(',')[0].strip(): ln.split(',')[1].strip() for ln in lines[1:] if ',' in ln}


def render_offT():
    t0 = time.time()
    os.makedirs(OFFT_DIR, exist_ok=True)
    curve = load_target_curve()
    id2g = id2group()
    lfs = [lf for lf in sorted(f for f in os.listdir(paths.TRAIN_IR_LBL) if f.endswith('.json')) if id2g.get(lf[:-5]) in ('G01', 'G02', 'G03', 'G04')]
    n = 0
    for lf in lfs:
        ann = json.load(open(os.path.join(paths.TRAIN_IR_LBL, lf), encoding='utf-8'))
        shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
        if not shapes: continue
        gray = lib.imread(os.path.join(paths.TRAIN_IR_IMG, lf[:-5] + '.jpg'), cv2.IMREAD_GRAYSCALE)
        im_t = render_with_curve(gray, curve, lo_pct=1.0, hi_pct=99.6, gamma=1.0, shift=0.0)
        ok, buf = cv2.imencode('.jpg', im_t, [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok
        buf.tofile(os.path.join(OFFT_DIR, f'offT_{lf[:-5]}.jpg'))
        n += 1
    return dict(n_label_files_G14=len(lfs), n_rendered=n, seconds=round(time.time() - t0, 1))


def extract_feats():
    t0 = time.time()
    id2g = id2group()
    Xs, ys, gs = [], [], []
    for lf in sorted(f for f in os.listdir(paths.TRAIN_IR_LBL) if f.endswith('.json')):
        stem = lf[:-5]
        g = id2g.get(stem, 'UNK')
        if g not in ('G01', 'G02', 'G03', 'G04'): continue
        im_fp = os.path.join(OFFT_DIR, f'offT_{stem}.jpg')
        if not os.path.exists(im_fp): continue
        ann = json.load(open(os.path.join(paths.TRAIN_IR_LBL, lf), encoding='utf-8'))
        shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
        if not shapes: continue
        bgr = lib.imread(im_fp, cv2.IMREAD_COLOR)
        qs = [s['points'] for s in shapes]
        Xs.append(extract_rgb_wh_36(bgr, qs))
        ys.append(np.array([1 if s['label'] == 'hotspot' else 0 for s in shapes], np.int32))
        gs.append(np.array([g] * len(shapes)))
    X_tr = np.concatenate(Xs); y_tr = np.concatenate(ys); g_tr = np.concatenate(gs)
    k0, _ = paths.k0_and_mods87()
    v87 = lib.load_json(paths.V87F)
    Xte_l = []
    for k in k0:
        bgr = lib.imread(os.path.join(lib.C.DATA, *k.split('/')), cv2.IMREAD_COLOR)
        qs = [o['points'] for o in v87[k] if o['label'] in ('solar_panel', 'hotspot')]
        Xte_l.append(extract_rgb_wh_36(bgr, qs))
    X_te = np.concatenate(Xte_l)
    np.savez_compressed(FEAT_OUT, X_tr=X_tr, y_tr=y_tr, g_tr=g_tr, X_te=X_te)
    return dict(X_tr=list(X_tr.shape), pos=int(y_tr.sum()), X_te=list(X_te.shape), seconds=round(time.time() - t0, 1))


def best_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); pr = np.arange(1, len(ys) + 1)
    f1s = 2 * tp / (pr + ys.sum()); j = int(np.argmax(f1s))
    return float(f1s[j]), float(tp[j] / pr[j]), float(tp[j] / ys.sum())


def trees(feat_path=FEAT_OUT, out=None, logo=True):
    out = out or os.path.join(paths.REGEN, 'offT_rgb42_trees_test_pseudo.npz')
    t0 = time.time()
    z = np.load(feat_path, allow_pickle=True)
    X_tr, y_tr, g_tr, X_te = z['X_tr'], z['y_tr'], z['g_tr'], z['X_te']
    rep = {}
    if logo:
        oof_hgb = np.zeros(len(y_tr)); oof_rf = np.zeros(len(y_tr)); oof_et = np.zeros(len(y_tr))
        for g in ('G01', 'G02', 'G03', 'G04'):
            trm = (g_tr != g); vam = (g_tr == g)
            sw = np.where(y_tr[trm] == 1, 15.0, 1.0)
            p_h = np.mean([HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=5.0, max_features=0.7, random_state=s).fit(X_tr[trm], y_tr[trm], sample_weight=sw).predict_proba(X_tr[vam])[:, 1] for s in range(3)], axis=0)
            oof_hgb[vam] = logit(p_h)
            rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=15, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=0).fit(X_tr[trm], y_tr[trm])
            oof_rf[vam] = logit(rf.predict_proba(X_tr[vam])[:, 1])
            et = ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=15, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=0).fit(X_tr[trm], y_tr[trm])
            oof_et[vam] = logit(et.predict_proba(X_tr[vam])[:, 1])
        for nm, oof in [('HGB-3seed', oof_hgb), ('RF-300', oof_rf), ('ET-300', oof_et)]:
            ap = average_precision_score(y_tr, oof); f1, p, r = best_f1(y_tr, oof)
            rep[f'LOGO4_{nm}'] = dict(AP=round(ap, 4), bestF1=round(f1, 4), P=round(p, 3), R=round(r, 3))
            print(f'  LOGO-4 {nm:10s} AP={ap:.4f} bestF1={f1:.4f} (P={p:.3f}, R={r:.3f})', flush=True)
    t1 = time.time()
    sw_all = np.where(y_tr == 1, 15.0, 1.0)
    te_hgb = np.mean([logit(HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, min_samples_leaf=30, l2_regularization=5.0, max_features=0.7, random_state=s).fit(X_tr, y_tr, sample_weight=sw_all).predict_proba(X_te)[:, 1]) for s in range(5)], axis=0)
    hgb_sec = time.time() - t1
    te_rf = logit(RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=15, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1])
    te_et = logit(ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=15, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1])
    te_tree = (zscore(te_hgb) + zscore(te_rf) + zscore(te_et)) / 3.0
    np.savez_compressed(out, te_hgb=te_hgb, te_rf=te_rf, te_et=te_et, te_tree=te_tree)
    rep.update(hgb5_fit_predict_seconds=round(hgb_sec, 1), seconds=round(time.time() - t0, 1))
    return rep


def run():
    m = dict(name='offT_rgb42_trees_test_pseudo')
    m['render'] = render_offT(); print('[render]', m['render'], flush=True)
    m['features'] = extract_feats(); print('[features]', m['features'], flush=True)
    m['trees'] = trees(); print('[trees]', m['trees'], flush=True)
    m['seconds'] = round(m['render']['seconds'] + m['features']['seconds'] + m['trees']['seconds'], 1)
    m['peak_rss_MB'] = paths.peak_rss_mb(); m['device'] = 'cpu'
    return m


if __name__ == '__main__':
    print(run())
