# -*- coding: utf-8 -*-
r"""模組分類器推論共用（逐字取自原程式，只刪去訓練/路徑部分）：
  R13 5 通道輸入與 R13Net  ← 05_實驗\cmd85\R13_W5NEXT\code\train_r13.py
  infer_image_4tta / load_model ← 05_實驗\cmd85\R13_W5NEXT\eval_r13_local.py
  W5 Net（ResNet18＋heatmap 頭）← 05_實驗\cmd85\W5\s2_train.py；crop / to_input ← 05_實驗\cmd85\W5\w5lib.py
  Palette（T 臂色盤反解）       ← 05_實驗\cmd85\W4\w4lib.py（LUT 改讀 frozen\assets\frozen_lut.npz）"""
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
import paths as P

# ======================= R13 (train_r13.py) =======================
OUT_H, OUT_W = 160, 256
HM_H, HM_W = OUT_H // 8, OUT_W // 8
ARCH_CFG = {
    'convnext_base':  dict(timm_name='convnext_base.fb_in22k_ft_in1k', img_hw=(160, 256), lr=1.5e-4, imgs_bs=6, use_hm=True),
    'convnext_small': dict(timm_name='convnext_small.fb_in22k_ft_in1k', img_hw=(160, 256), lr=2.0e-4, imgs_bs=6, use_hm=True),
    'swin_base':      dict(timm_name='swin_base_patch4_window7_224.ms_in22k_ft_in1k', img_hw=(224, 224), lr=1.0e-4, imgs_bs=6, use_hm=False),
    'swin_small':     dict(timm_name='swin_small_patch4_window7_224.ms_in22k_ft_in1k', img_hw=(224, 224), lr=1.5e-4, imgs_bs=6, use_hm=False),
    'effnetv2_m':     dict(timm_name='tf_efficientnetv2_m.in21k_ft_in1k', img_hw=(160, 256), lr=2.0e-4, imgs_bs=8, use_hm=True),
}


def quad4(q):
    q = np.asarray(q, np.float32).reshape(-1, 2)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(q))
    c = q.mean(0)
    return q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))].astype(np.float32)


def canon(q):
    q = quad4(q)
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, 0)
    return q


def warp_matrix(q):
    p0, p1, p2, p3 = canon(q)
    src = np.float32([p0 + (p0 - p1) + (p0 - p3), p1 + (p1 - p0) + (p1 - p2), p2 + (p2 - p3) + (p2 - p1), p3 + (p3 - p2) + (p3 - p0)])
    dst = np.float32([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]])
    return cv2.getPerspectiveTransform(src, dst)


_MASK_CACHE = {}


def center_mask(h=OUT_H, w=OUT_W):
    if (h, w) not in _MASK_CACHE:
        m = np.zeros((h, w), np.float32)
        m[h // 3:2 * h // 3, w // 3:2 * w // 3] = 1.0
        _MASK_CACHE[(h, w)] = m
    return _MASK_CACHE[(h, w)]


def crop_patch(v, q):
    M = warp_matrix(q)
    c = cv2.warpPerspective(v, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return c.astype(np.float32), M


def global_img_stats(v):
    nz = v[v > 5]
    if len(nz) < 32:
        return 128.0, 30.0
    med = float(np.median(nz))
    mad = float(np.median(np.abs(nz.astype(np.float32) - med)))
    return med, mad


def to_input_5ch(c_aug, c_raw, img_med, img_mad, rng=None, target_hw=(OUT_H, OUT_W)):
    ch0 = c_aug / 255.0
    med = np.median(c_aug); mad = np.median(np.abs(c_aug - med))
    ch1 = np.clip((c_aug - med) / (1.4826 * mad + 4.0), -4.0, 4.0) / 4.0
    ch2 = np.clip((c_raw - img_med) / (1.4826 * img_mad + 4.0), -4.0, 4.0) / 4.0
    if rng is not None:
        ch2 = np.clip(ch2 * rng.uniform(0.85, 1.15) + rng.normal(0.0, 0.05), -1.0, 1.0)
    ch2[c_raw <= 1.0] = 0.0
    ch3 = center_mask(OUT_H, OUT_W)
    blur = cv2.GaussianBlur(c_aug, (0, 0), 5.0)
    ch4 = np.clip((c_aug - blur) / 30.0, -3.0, 3.0) / 3.0
    x = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32)
    if target_hw != (OUT_H, OUT_W):
        th, tw = target_hw
        x = np.stack([cv2.resize(x[i], (tw, th), interpolation=cv2.INTER_LINEAR) for i in range(5)], axis=0)
    return x


class R13Net(nn.Module):
    def __init__(self, arch, pretrained=True):
        super().__init__()
        import timm
        cfg = ARCH_CFG[arch]
        self.arch = arch
        self.use_hm = cfg['use_hm']
        if self.use_hm:
            self.backbone = timm.create_model(cfg['timm_name'], pretrained=pretrained, in_chans=5, features_only=True)
            chs = self.backbone.feature_info.channels()
            self.hm_idx = 1 if len(chs) >= 4 else 0
            self.hm_head = nn.Sequential(nn.BatchNorm2d(chs[self.hm_idx]), nn.Conv2d(chs[self.hm_idx], 1, 1))
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(chs[-1], 1))
        else:
            self.backbone = timm.create_model(cfg['timm_name'], pretrained=pretrained, in_chans=5, num_classes=1, drop_rate=0.2)

    def forward(self, x):
        if self.use_hm:
            feats = self.backbone(x)
            f_last = feats[-1]
            if f_last.ndim == 4 and f_last.shape[-1] == self.head[1].in_features and f_last.shape[1] != self.head[1].in_features:
                f_last = f_last.permute(0, 3, 1, 2)
            lg = self.head(f_last.mean(dim=(2, 3))).squeeze(1)
            f_hm = feats[self.hm_idx]
            hm = self.hm_head(f_hm)
            if hm.shape[-2:] != (HM_H, HM_W):
                hm = F.interpolate(hm, size=(HM_H, HM_W), mode='bilinear', align_corners=False)
            return lg, hm.squeeze(1)
        else:
            lg = self.backbone(x).squeeze(1)
            return lg, None


# ======================= eval_r13_local.py =======================
@torch.inference_mode()
def infer_image_4tta(model, v_u8, quads, target_hw, batch_size=64, dev='cuda'):
    if len(quads) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    img_med, img_mad = global_img_stats(v_u8)
    h0, h1 = HM_H // 3, 2 * HM_H // 3
    w0, w1 = HM_W // 3, 2 * HM_W // 3
    ps_out, hms_out = [], []
    xs_all = []
    for q in quads:
        cc = crop_patch(v_u8, q)[0]
        xs_all.append(to_input_5ch(cc, cc, img_med, img_mad, rng=None, target_hw=target_hw))
    for start in range(0, len(xs_all), batch_size):
        bx0 = torch.from_numpy(np.stack(xs_all[start:start + batch_size])).to(dev, non_blocking=True)
        p_sum = np.zeros(len(bx0), np.float64)
        hm_sum = np.zeros(len(bx0), np.float64)
        for dims in (None, (-1,), (-2,), (-2, -1)):
            bx = bx0 if dims is None else torch.flip(bx0, dims=dims)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, hm = model(bx)
            p_sum += lg.float().sigmoid().cpu().numpy()
            if hm is not None:
                hm_sum += hm[:, h0:h1, w0:w1].float().sigmoid().amax(dim=(1, 2)).cpu().numpy()
            else:
                hm_sum += lg.float().sigmoid().cpu().numpy()
        ps_out.append((p_sum * 0.25).astype(np.float32))
        hms_out.append((hm_sum * 0.25).astype(np.float32))
    return np.concatenate(ps_out), np.concatenate(hms_out)


def load_model(ckpt_path, use_ema=True, dev='cuda'):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ck['arch']; arm = ck['arm']; cfg = ARCH_CFG[arch]
    net = R13Net(arch, pretrained=False).to(dev).eval()
    sd = ck['ema'] if (use_ema and 'ema' in ck) else ck['net']
    net.load_state_dict(sd)
    return net, arch, arm, cfg


# ======================= W5 (s2_train.Net, w5lib) =======================
class W5Net(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.l2, self.l3, self.l4 = m.layer2, m.layer3, m.layer4
        self.hm = nn.Conv2d(128, 1, 1)
        self.fc = nn.Linear(512, 1)

    def forward(self, x):
        f2 = self.l2(self.stem(x)); f4 = self.l4(self.l3(f2))
        return self.fc(f4.mean((2, 3))).squeeze(1), self.hm(f2).squeeze(1)


def w5_crop(v, q):
    M = warp_matrix(q)     # w5lib.warp_matrix 與 R13 相同（OUT 160×256）
    c = cv2.warpPerspective(v, M, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return c.astype(np.float32), M


def w5_to_input(c):
    med = np.median(c); mad = np.median(np.abs(c - med))
    rel = np.clip((c - med) / (1.4826 * mad + 4.0), -4, 4) / 4.0
    return np.stack([c / 255.0, rel, center_mask()]).astype(np.float32)


# ======================= W4 Palette (w4lib.py) =======================
def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


class Palette:
    def __init__(self, curve, T):
        self.curve = np.asarray(curve, np.float64)
        self.T = np.asarray(T, np.float64)
        self.tree = cKDTree(self.curve)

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


_PAL = {}


def palette_target():
    if 'target' not in _PAL:
        z = np.load(P.LUT)
        _PAL['target'] = Palette(z['target_curve'], np.linspace(0, 1, 1024))
    return _PAL['target']
