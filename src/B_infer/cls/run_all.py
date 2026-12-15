# -*- coding: utf-8 -*-
"""Run the module classifiers using the provided weights."""
import os, sys, json, pickle, time
import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paths as P  # noqa: E402
import lib  # noqa: E402
import bench  # noqa: E402
import clslib as K  # noqa: E402

ARCHS = ('swin_small', 'convnext_small', 'effnetv2_m')


class Inputs:
    def __init__(self):
        self.k0 = sorted(pickle.load(open(P.K0_PKL, 'rb')))
        s87 = lib.load_json(P.V87F)
        self.mods = {k: [o for o in s87[k] if o['label'] in ('solar_panel', 'hotspot')] for k in self.k0}
        self.n_pseudo = sum(len(self.mods[k]) for k in self.k0)
        self._bgr = None; self._T = None; self._gray = None

    @property
    def bgr(self):
        if self._bgr is None:
            self._bgr = {k: lib.imread(os.path.join(P.C.DATA, *k.split('/')), cv2.IMREAD_COLOR) for k in self.k0}
        return self._bgr

    def G(self, k):
        return cv2.cvtColor(self.bgr[k], cv2.COLOR_BGR2GRAY)

    @property
    def T(self):
        if self._T is None:
            t = time.time(); pal = K.palette_target()
            self._T = {k: pal.to_T8(self.bgr[k])[..., 0] for k in self.k0}
            self.t_T8 = time.time() - t
            print(f'[prep] T 色盤反解 200 張：{self.t_T8:.1f} s（CPU）', flush=True)
        return self._T

    @property
    def gray(self):
        if self._gray is None:
            v145b = lib.load_json(P.V145B)
            kp = set(self.k0)
            te_keys = sorted(k for k in v145b if '/IR/' in k and k not in kp)
            self._gray = []
            for k in te_keys:
                objs = [o for o in v145b[k] if o['label'] in ('solar_panel', 'hotspot')]
                if not objs:
                    continue
                v = lib.imread(os.path.join(P.C.DATA, *k.split('/')), cv2.IMREAD_GRAYSCALE)
                self._gray.append((k, v, [K.quad4(o['points']) for o in objs]))
            self.n_gray = sum(len(q) for _, _, q in self._gray)
        return self._gray


def save(name, arr):
    os.makedirs(P.REGEN, exist_ok=True)
    np.save(os.path.join(P.REGEN, name), arr)


@torch.inference_mode()
def run_w5(I):
    dev = 'cuda'
    h0, h1 = K.HM_H // 3, 2 * K.HM_H // 3
    w0, w1 = K.HM_W // 3, 2 * K.HM_W // 3
    for arm in ('G', 'T'):
        imgs = {k: I.G(k) for k in I.k0} if arm == 'G' else I.T
        with bench.GpuRun(f'cls_w5_{arm}', n_images=len(I.k0)) as g:
            models = []
            for seed in (0, 1):
                m = K.W5Net(pretrained=False).to(dev).eval()
                m.load_state_dict(torch.load(P.w5(arm, seed), map_location='cpu', weights_only=True)['net'])
                models.append((seed, m))
            probs = {0: [], 1: []}; hm_maxs = {0: [], 1: []}
            for k in I.k0:
                v = imgs[k]
                quads = [K.quad4(o['points']) for o in I.mods[k]]
                if not quads:
                    continue
                for start in range(0, len(quads), 128):
                    batch = np.stack([K.w5_to_input(K.w5_crop(v, q)[0]) for q in quads[start:start + 128]])
                    bx = torch.from_numpy(batch).to(dev)
                    for seed, m in models:
                        with torch.autocast('cuda'):
                            logits, hm = m(bx)
                        probs[seed].append(logits.float().sigmoid().cpu().numpy())
                        hm_maxs[seed].append(hm[:, h0:h1, w0:w1].float().sigmoid().amax(dim=(1, 2)).cpu().numpy())
            g.extra = dict(models=2, n_modules=I.n_pseudo, note='兩種子同批推論；T 臂色盤反解時間另計')
        for seed in (0, 1):
            p_arr = np.concatenate(probs[seed]).astype(np.float32)
            assert len(p_arr) == I.n_pseudo and np.isfinite(p_arr).all()
            save(f'w5_{arm}_s{seed}_test_prob.npy', p_arr)
        del models; torch.cuda.empty_cache()


def _run_r13like(name, ckpt, sets):
    """sets：[(輸出檔名, [(v, quads), ...])]"""
    net, arch, arm, cfg = K.load_model(ckpt, use_ema=True)
    n_img = sum(len(s[1]) for s in sets)
    with bench.GpuRun(name, n_images=n_img) as g:
        for fn, items in sets:
            ps = []
            for v, qs in items:
                p, h = K.infer_image_4tta(net, v, qs, cfg['img_hw'], batch_size=64)
                ps.append(p)
            pa = np.concatenate(ps)
            save(fn, pa)
        g.extra = dict(arch=arch, arm=arm, outputs=[s[0] for s in sets], n_modules=[int(sum(len(q) for _, q in s[1])) for s in sets])
    del net; torch.cuda.empty_cache()


def pseudo_items(I, arm):
    return [((I.G(k) if arm == 'G' else I.T[k]), [K.quad4(o['points']) for o in I.mods[k]]) for k in I.k0]


def gray_items(I):
    return [(v, qs) for _, v, qs in I.gray]


def run_r13(I):
    for a in ARCHS:
        _run_r13like(f'cls_r13_{a}_G', P.r13(a, 'G'), [(f'r13_{a}_G_s0_ema_test_gray_p.npy', gray_items(I))])


def run_vlm3(I):
    for a in ARCHS:
        for arm in ('G', 'T'):
            sets = [(f'{a}_{arm}_s0_vlm3_ema_test_pseudo_p.npy', pseudo_items(I, arm))]
            if arm == 'G':
                sets.append((f'{a}_G_s0_vlm3_ema_test_gray_p.npy', gray_items(I)))
            _run_r13like(f'cls_vlm3_{a}_{arm}', P.vlm3(a, arm), sets)


def run_r21(I):
    items = [(I.bgr[k][:, :, 0], [K.quad4(o['points']) for o in I.mods[k]]) for k in I.k0]
    for a in ARCHS:
        _run_r13like(f'cls_r21_{a}_G_B', P.r21(a), [(f'r21_{a}_G_test_pseudo_B_p.npy', items)])


def main():
    which = sys.argv[1:] or ['w5', 'r13', 'vlm3', 'r21']
    t0 = time.time()
    I = Inputs()
    for w in which:
        {'w5': run_w5, 'r13': run_r13, 'vlm3': run_vlm3, 'r21': run_r21}[w](I)
    info = dict(groups=which, total_seconds=round(time.time() - t0, 1), t_T8_prep_seconds=round(getattr(I, 't_T8', 0.0), 1),
                n_pseudo_modules=I.n_pseudo, n_gray_modules=getattr(I, 'n_gray', None), n_gray_images=len(I._gray) if I._gray else None)
    os.makedirs(os.path.join(P.REGEN, '_metrics'), exist_ok=True)
    json.dump(info, open(os.path.join(P.REGEN, '_metrics', 'cls_run_all_' + '_'.join(which) + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[cls run_all]', info, flush=True)


if __name__ == '__main__':
    main()
