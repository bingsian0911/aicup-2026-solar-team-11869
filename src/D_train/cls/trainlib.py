# -*- coding: utf-8 -*-
r"""R13 系訓練輔助（逐字取自 05_實驗\cmd85\R13_W5NEXT\code\train_r13.py）：present_aug、neighbor_counts、fast_module_mean、jitter、heat_target、ModelEMA、collate。
模型與輸入（R13Net、crop_patch、to_input_5ch…）沿用 src\B_infer\cls\clslib.py（同一份逐字副本）。"""
import os, sys, math, copy
import numpy as np
import cv2
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'B_infer', 'cls'))
import paths as P  # noqa: E402,F401
from clslib import *  # noqa: E402,F401,F403
from clslib import quad4, HM_H, HM_W  # noqa: E402

POSW, HM_W_LOSS, HM_POSW, CONS_W = 2.0, 0.5, 10.0, 1.0


def present_aug(c, rng, mod_long=85.0):
    x = c.copy()
    blackm = x <= 1.0
    if rng.random() < 0.8:
        xs = np.linspace(0, 255, 7); ys = np.sort(rng.uniform(0, 255, 5)); ys = np.concatenate([[0], ys, [255]])
        ys = 0.5 * ys + 0.5 * xs
        x = np.interp(x, xs, ys)
    g = rng.uniform(0.6, 1.6); x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    x = (x - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-20, 20)
    if rng.random() < 0.3:
        hi = np.quantile(x, 1 - rng.uniform(0, 0.15)); x = np.minimum(x, hi)
    x = np.clip(x, 0, 255)
    if rng.random() < 0.6:
        s = rng.uniform(30, 60) / mod_long
        if s < 1:
            h, w = x.shape
            sm = cv2.resize(x, (max(4, round(w * s)), max(4, round(h * s))), interpolation=cv2.INTER_AREA)
            x = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.05, 1.3))
    if rng.random() < 0.5:
        ok, enc = cv2.imencode('.jpg', np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(30, 95))])
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    x = x + rng.normal(0, rng.uniform(0, 4), x.shape)
    x = np.clip(x, 0, 255).astype(np.float32)
    x[blackm] = 0.0
    return x


def neighbor_counts(quads):
    c = quads.mean(1)
    side = np.array([max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])) for q in quads])
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    return ((d < 1.3 * side[:, None]).sum(1) - 1)


def fast_module_mean(v, q):
    qq = np.rint(quad4(q)).astype(np.int32)
    x0, y0 = max(0, int(qq[:, 0].min())), max(0, int(qq[:, 1].min()))
    x1, y1 = min(v.shape[1], int(qq[:, 0].max()) + 1), min(v.shape[0], int(qq[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    sub = v[y0:y1, x0:x1]
    m = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(m, [qq - np.array([x0, y0], np.int32)], 1)
    s = sub[m > 0]
    return float(s.mean()) if len(s) else 0.0


def jitter(q, rng):
    side = np.sqrt(abs(cv2.contourArea(q.astype(np.float32))))
    return (q + rng.normal(0, 0.03 * side, q.shape)).astype(np.float32)


def heat_target(boxes, M):
    t = np.zeros((HM_H, HM_W), np.float32)
    if len(boxes) == 0:
        return t
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1).astype(np.float32)
    p = cv2.perspectiveTransform(c.reshape(-1, 1, 2), M).reshape(-1, 2) / 8.0
    yy, xx = np.mgrid[0:HM_H, 0:HM_W] + 0.5
    for x, y in p:
        if -2 <= x <= HM_W + 2 and -2 <= y <= HM_H + 2:
            t = np.maximum(t, np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2)))
    return t


class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def collate(b):
    return tuple(torch.from_numpy(np.concatenate([x[k] for x in b])) for k in range(4))
