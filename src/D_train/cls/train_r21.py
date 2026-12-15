# -*- coding: utf-8 -*-
"""Train a classifier jointly on official and external infrared data."""
import os, sys, time, math, json, pickle, argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import trainlib as R13  # noqa: E402
import paths as P  # noqa: E402
import lib  # noqa: E402

DATA = P.C.DATA
EXT_IMG = os.path.join(P.PKG, 'train_data', 'w5_img')
VLM_META = os.path.join(P.C.FROZEN, 'vlm_labels', 'train_meta_official_v3_vlm.pkl')
OUT = os.path.join(P.C.OUT, 'D_train', 'r21')


def load_official_g14_items():
    tr_img_dir = os.path.join(DATA, 'train', 'IR', 'image')
    tr_lbl_dir = os.path.join(DATA, 'train', 'IR', 'label')
    id2g = {}
    for ln in open(os.path.join(DATA, 'train_groups.csv'), encoding='utf-8-sig').read().splitlines()[1:]:
        parts = ln.strip().split(',')
        if len(parts) >= 2:
            id2g[parts[0].strip()] = parts[1].strip()
    items = []
    for fn in sorted(os.listdir(tr_lbl_dir)):
        if not fn.endswith('.json'):
            continue
        stem = fn[:-5]
        g = id2g.get(stem, 'UNK')
        if g not in ('G01', 'G02', 'G03', 'G04'):
            continue
        ann = json.load(open(os.path.join(tr_lbl_dir, fn), encoding='utf-8'))
        shapes = [s for s in ann.get('shapes', []) if s['label'] in ('solar_panel', 'hotspot')]
        if not shapes:
            continue
        quads = np.array([R13.quad4(s['points']) for s in shapes], dtype=np.float32)
        y = np.array([s['label'] == 'hotspot' for s in shapes], dtype=bool)
        items.append(dict(key=stem, dom='official', group=g, img_path=os.path.join(tr_img_dir, f'{stem}.jpg'),
                          quads=quads, y=y, ign=np.zeros(len(y), bool), hard_neg=np.zeros(len(y), bool), boxes=np.zeros((0, 4), np.float32)))
    print(f"Loaded Official G01-G04: {len(items)} imgs, {sum(int(it['y'].sum()) for it in items)} GT hotspots", flush=True)
    return items


class JointOfficialVLMDataset(Dataset):
    def __init__(self, off_items, ext_items, ext_arm, seed, epoch, target_hw, n_off_pos=320, n_off_neg=160, n_ext_pos=360, n_ext_neg=240):
        rng = np.random.default_rng(seed * 1000 + epoch)
        sel = []
        by_g = {}
        for it in off_items:
            by_g.setdefault(it['group'], []).append(it)
        gs = sorted(by_g.keys())
        per_g_pos = max(1, n_off_pos // len(gs))
        per_g_neg = max(1, n_off_neg // len(gs))
        for g in gs:
            g_pos = [it for it in by_g[g] if it['y'].any()]
            g_neg = [it for it in by_g[g] if not it['y'].any()]
            if g_pos:
                idx = rng.choice(len(g_pos), per_g_pos, replace=per_g_pos > len(g_pos))
                sel += [g_pos[i] for i in idx]
            if g_neg:
                idx = rng.choice(len(g_neg), per_g_neg, replace=per_g_neg > len(g_neg))
                sel += [g_neg[i] for i in idx]
            elif g_pos:
                idx = rng.choice(len(g_pos), per_g_neg, replace=per_g_neg > len(g_pos))
                sel += [g_pos[i] for i in idx]
        for d, wp, wn in [('india', 0.60, 0.35), ('pvo', 0.20, 0.30), ('pvd', 0.20, 0.35)]:
            di = [it for it in ext_items if it['dom'] == d]
            dp = [it for it in di if np.asarray(it['y'], bool).any()]
            dn = [it for it in di if (not np.asarray(it['y'], bool).any()) and np.asarray(it.get('hard_neg', False), bool).any()]
            kp = int(n_ext_pos * wp); kn = int(n_ext_neg * wn)
            if dp and kp > 0:
                idx = rng.choice(len(dp), kp, replace=kp > len(dp))
                sel += [dp[i] for i in idx]
            if dn and kn > 0:
                idx = rng.choice(len(dn), kn, replace=kn > len(dn))
                sel += [dn[i] for i in idx]
        self.sel = [sel[i] for i in rng.permutation(len(sel))]
        self.ext_arm = ext_arm
        self.base = seed * 100003 + epoch * 7919
        self.target_hw = target_hw
        self.ext_img_dir = os.path.join(EXT_IMG, ext_arm)

    def __len__(self):
        return len(self.sel)

    def __getitem__(self, i):
        it = self.sel[i]; rng = np.random.default_rng(self.base + i)
        cv2.setNumThreads(1)
        if it['dom'] == 'official':
            v = cv2.imdecode(np.fromfile(it['img_path'], np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            v = cv2.imdecode(np.fromfile(os.path.join(self.ext_img_dir, it['key'] + '.png'), np.uint8), cv2.IMREAD_UNCHANGED)
        img_med, img_mad = R13.global_img_stats(v)
        q = it['quads']
        y = np.asarray(it['y'], bool)
        ign = np.asarray(it.get('ign', np.zeros(len(y), bool)), bool)
        hn = np.asarray(it.get('hard_neg', np.zeros(len(y), bool)), bool)
        pos = np.flatnonzero(y & (~ign))
        valid_neg = np.flatnonzero((~y) & (~ign))
        vlm_hn = np.flatnonzero(hn & (~y) & (~ign))
        pos = rng.permutation(pos)[:4]
        chosen = list(pos)
        neg_quota = 5 if len(pos) > 0 else 4
        picked_neg = []
        if len(vlm_hn):
            picked_neg += list(rng.choice(vlm_hn, min(2, len(vlm_hn)), replace=False))
        rem_neg = np.setdiff1d(valid_neg, picked_neg)
        if len(rem_neg) and len(picked_neg) < neg_quota:
            nb = R13.neighbor_counts(q)
            means = np.array([R13.fast_module_mean(v, x) for x in q[rem_neg]])
            hard = rem_neg[(means >= np.quantile(means, 0.80)) | (nb[rem_neg] <= 2)]
            need = neg_quota - len(picked_neg)
            if len(hard):
                picked_neg += list(rng.choice(hard, min(max(2, need // 2 + 1), len(hard)), replace=False))
            rest = np.setdiff1d(valid_neg, picked_neg)
            need2 = neg_quota - len(picked_neg)
            if need2 > 0 and len(rest):
                picked_neg += list(rng.choice(rest, min(need2, len(rest)), replace=False))
        chosen += picked_neg
        X1, X2, Y = [], [], []
        for m in chosen:
            qq = R13.jitter(q[m], rng)
            c, _ = R13.crop_patch(v, qq)
            if rng.random() < 0.5: c = c[:, ::-1]
            if rng.random() < 0.5: c = c[::-1]
            c = np.ascontiguousarray(c)
            X1.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            X2.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            Y.append(1.0 if y[m] else 0.0)
        return np.stack(X1), np.stack(X2), np.array(Y, np.float32)


def collate3(b):
    return tuple(torch.from_numpy(np.concatenate([x[k] for x in b])) for k in range(3))


def train_joint(arch, init_arm, off_train, ext_items, out_dir, epochs=4, lr=4e-5, seed=0, smoke_steps=None):
    cfg = R13.ARCH_CFG[arch]
    dev = 'cuda'
    init_pt = P.vlm3(arch, init_arm)
    net = R13.R13Net(arch, pretrained=False).to(dev)
    ck0 = torch.load(init_pt, map_location='cpu', weights_only=False)
    net.load_state_dict(ck0['ema'] if 'ema' in ck0 else ck0['net'])
    ema = R13.ModelEMA(net, decay=0.990)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
    bs = 4
    steps_per = math.ceil((320 + 160 + 360 + 240) / bs)
    total = epochs * steps_per
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps_per // 3)) * 0.5 * (1.0 + math.cos(math.pi * min(s, total) / max(1, total))))
    posw = torch.tensor(3.0, device=dev)
    for ep in range(epochs):
        t0 = time.time()
        ds = JointOfficialVLMDataset(off_train, ext_items, init_arm, seed + 500, ep, cfg['img_hw'])
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, collate_fn=collate3, pin_memory=True, prefetch_factor=2)
        net.train(); agg = 0.0; n = 0
        for x1, x2, y in dl:
            x = torch.cat([x1, x2]).to(dev, non_blocking=True)
            yy = torch.cat([y, y]).to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, _ = net(x)
            lg = lg.float()
            l_cls = F.binary_cross_entropy_with_logits(lg, yy, pos_weight=posw)
            p = torch.sigmoid(lg); B = len(y)
            l_cons = ((p[:B] - p[B:]) ** 2).mean()
            loss = l_cls + R13.CONS_W * l_cons
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sched.step(); ema.update(net)
            agg += loss.item(); n += 1
            if smoke_steps and n >= smoke_steps:
                break
        print(f"  [{os.path.basename(out_dir)}] ep {ep+1}/{epochs} loss={agg/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(dict(net=net.state_dict(), ema=ema.ema.state_dict(), arch=arch, arm=init_arm, cfg=cfg), os.path.join(out_dir, 'final.pt'))
    del net, opt, sched, ema
    torch.cuda.empty_cache()


def infer_B(ckpt, out_npy, smoke=False):
    """infer_wh_b_channel_all_models.py 的 [B] 推論（EMA 權重、4× 翻轉 TTA、批次 64）。"""
    import clslib as K
    k0 = sorted(pickle.load(open(P.K0_PKL, 'rb')))
    if smoke:
        k0 = k0[:2]
    s87 = lib.load_json(P.V87F)
    net, arch, arm, cfg = K.load_model(ckpt, use_ema=True)
    ps = []
    for k in k0:
        bgr = lib.imread(os.path.join(DATA, *k.split('/')), cv2.IMREAD_COLOR)
        qs = [K.quad4(o['points']) for o in s87[k] if o['label'] in ('solar_panel', 'hotspot')]
        p, _ = K.infer_image_4tta(net, bgr[:, :, 0], qs, cfg['img_hw'], batch_size=64)
        ps.append(p)
    np.save(out_npy, np.concatenate(ps))
    del net; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archs', nargs='*', default=['effnetv2_m', 'swin_small', 'convnext_small'])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--logo4', action='store_true')
    ap.add_argument('--torch-seed', type=int, default=None)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if a.torch_seed is not None:
        torch.manual_seed(a.torch_seed)
    off_items = load_official_g14_items()
    ext_items = pickle.load(open(VLM_META, 'rb'))
    os.makedirs(a.out, exist_ok=True)
    if a.logo4:
        for val_g in ['G01', 'G02', 'G03', 'G04']:
            tr_off = [it for it in off_items if it['group'] != val_g]
            train_joint('effnetv2_m', 'G', tr_off, ext_items, os.path.join(a.out, f'logo4_ef_{val_g}'), epochs=3, lr=4e-5, seed=10,
                        smoke_steps=3 if a.smoke else None)
    for arch in a.archs:
        tag = f'{arch}_G_offvlm'
        od = os.path.join(a.out, tag)
        t0 = time.time()
        train_joint(arch, 'G', off_items, ext_items, od, epochs=1 if a.smoke else 4, lr=4e-5, seed=2026, smoke_steps=3 if a.smoke else None)
        t_train = time.time() - t0
        t0 = time.time()
        os.makedirs(os.path.join(a.out, 'cache'), exist_ok=True)
        out_npy = os.path.join(a.out, 'cache', f'r21_{arch}_G_test_pseudo_B_p.npy')
        infer_B(os.path.join(od, 'final.pt'), out_npy, smoke=a.smoke)
        info = dict(tag=tag, train_seconds=round(t_train, 1), infer_seconds=round(time.time() - t0, 1),
                    torch_max_allocated_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1), smoke=a.smoke)
        json.dump(info, open(os.path.join(od, 'train_info.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('[r21]', info, flush=True)


if __name__ == '__main__':
    main()
