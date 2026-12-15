# -*- coding: utf-8 -*-
"""P44-HP 共用：修正版裁塊（像素中心慣例）、兩框架平均解碼、常數規則、三種子 ensemble。規格見 protocol.md。"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# [打包修補] 原為把 work\p30pq、p26q、mytools、rpb22 加入 sys.path；本套件 p26q.py 與本檔同資料夾。
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import p26q as P  # noqa: E402

CROP_OLD = P.crop_roi
H1 = ["G06", "G12", "G10"]
H2 = ["G08", "G07", "G11"]
RULES = {"R0": lambda s: 0.0, "R1": lambda s: 0.5, "R2": lambda s: 0.25, "R3": lambda s: 0.5 if s < 100.0 else 0.25}


def crop_roi_fixed(img_bgr, fr):
    """像素中心慣例：ROI 第 (j,k) 格中心 ↔ 連續座標 o+(j+.5)a+(k+.5)b；取樣索引再減 0.5。"""
    c, u, v, Lu, Lv = fr
    a = P.EXPAND * Lu / P.ROI * u
    b = P.EXPAND * Lv / P.ROI * v
    o = c - P.EXPAND * Lu / 2 * u - P.EXPAND * Lv / 2 * v + 0.5 * a + 0.5 * b - 0.5
    M = np.array([[a[0], b[0], o[0]], [a[1], b[1], o[1]]], dtype=np.float64)
    roi = cv2.warpAffine(img_bgr, M, (P.ROI, P.ROI), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return roi[:, :, ::-1].copy()


def make_ens(paths):
    import torch

    class Ens(torch.nn.Module):
        def __init__(self):
            super().__init__()
            ms = []
            for p in paths:
                m = P.build_model(pretrained=False)
                m.load_state_dict(torch.load(p, map_location="cpu"))
                ms.append(m)
            self.ms = torch.nn.ModuleList(ms)

        def forward(self, x):
            return torch.stack([m(x).float() for m in self.ms]).mean(0)
    return Ens()


def tta_core(model, canvas, objs, dev, crop):
    """兩框架各推論一次。回傳 dict：idx、avg(n,4,2)、ok(n)、short(n)、c1/c2（兩框架解碼中心）、uy、fb（安全退回數）、gate（閘門退回數）。"""
    import torch
    idx = [i for i, o in enumerate(objs) if o["label"] == P.LABEL and len(o["points"]) == 4]
    core = {"idx": idx, "n": len(idx), "fb": 0, "gate": 0}
    if not idx:
        return core
    frs = [P.frame_of(objs[i]["points"]) for i in idx]
    frs2 = [(c, -u, -v, Lu, Lv) for c, u, v, Lu, Lv in frs]
    rois = np.stack([crop(canvas, fr) for fr in frs + frs2])
    with torch.no_grad():
        res = np.concatenate([model(P.to_tensor(rois[i:i + 128], dev)).float().cpu().numpy() for i in range(0, len(rois), 128)])
    n = len(idx)
    avg, ok, short, c1, c2, uy = [], [], [], [], [], []
    for j in range(n):
        dec = []
        safe = True
        for fr, r in ((frs[j], res[j]), (frs2[j], res[n + j])):
            c, u, v, Lu, Lv = fr
            d = r[:8].reshape(4, 2) / P.OFFS
            new = P.canon_corners(*fr) + (d[:, :1] * u[None] + d[:, 1:2] * v[None]) * min(Lu, Lv)
            if np.any(np.linalg.norm(d, axis=1) > P.FALLBACK_FRAC) or not P.is_convex_simple(new):
                safe = False
            dec.append(new)
        a = (dec[0] + np.roll(dec[1], 2, axis=0)) / 2
        if safe and not P.is_convex_simple(a):
            safe = False
        gain = (res[j][8] + res[n + j][8]) / 2 / P.OFFS
        g_ok = gain > P.GATE_TAU
        if not safe:
            core["fb"] += 1
        elif not g_ok:
            core["gate"] += 1
        avg.append(a); ok.append(safe and g_ok); short.append(min(frs[j][3], frs[j][4]))
        c1.append(dec[0].mean(0)); c2.append(dec[1].mean(0)); uy.append(frs[j][1][1])
    core.update(avg=np.array(avg), ok=np.array(ok), short=np.array(short), c1=np.array(c1), c2=np.array(c2), uy=np.array(uy))
    return core


def apply_rule(objs, core, rule):
    out = [dict(o) for o in objs]
    f = RULES[rule]
    for j, i in enumerate(core["idx"]):
        if core["ok"][j]:
            out[i]["points"] = (core["avg"][j] + f(float(core["short"][j]))).tolist()
    return out
