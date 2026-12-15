# -*- coding: utf-8 -*-
r"""D：模組分類器群的長時間訓練（只改路徑的副本；超參數逐字不變）。
  w5   ← 05_實驗\cmd85\W5\s2_train.py           ResNet18 3 通道，14 epochs，AdamW 3e-4，fp16 AMP；原在 Colab Tesla T4（每隻約 1–1.5 h）
  r13  ← 05_實驗\cmd85\R13_W5NEXT\train_r13_local.py（effnetv2_m／convnext_small：本機 3060，10 epochs，bf16，批次 4，PER_EPOCH 646/750/750）
         ← 05_實驗\cmd85\R13_W5NEXT\code\train_r13.py（swin_small：原在 Colab T4，18 epochs，fp16＋GradScaler，T4 自動批次 3，PER_EPOCH 1292/1300/1300）
  vlm3 ← 05_實驗\cmd85\R20_OFFICIAL_RELABEL\train_r20_vlm.py run_ft（R13 EMA 起點，6 epochs，lr swin 5e-5／其他 6e-5，POSW 3.5，EMA 0.992，bf16，批次 4）
訓練資料：train_data\w5_img\{G,T}\（外部影像 7,716 張）、train_data\w5_train_meta.pkl（W5／R13 標註）、frozen\vlm_labels\train_meta_official_v3_vlm.pkl（VLM3）。
輸出：out\D_train\<族>\<tag>\final.pt；訓練後以 src\B_infer\cls 的同一推論函式產生測試快取到 out\D_train\<族>\cache\。
用法：python src\D_train\cls\train_long.py w5   G:0 [T:0 G:1 T:1] [--smoke]
      python src\D_train\cls\train_long.py r13  effnetv2_m:G [convnext_small:T swin_small:G ...] [--smoke] [--colab-mode]
      python src\D_train\cls\train_long.py vlm3 swin_small:G [effnetv2_m:T ...] [--smoke] [--init-dir out\D_train\r13]"""
import os, sys, time, math, json, pickle, argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import trainlib as R13  # noqa: E402
import paths as P  # noqa: E402
# 預訓練起點：timm（R13）在 weights\hf\hub（config.HF_HOME，離線）；torchvision ResNet18（W5）在 weights\torch_home
os.environ.setdefault('TORCH_HOME', os.path.join(P.PKG, 'weights', 'torch_home'))

IMG = os.path.join(P.PKG, 'train_data', 'w5_img')
TM = os.path.join(P.PKG, 'train_data', 'w5_train_meta.pkl')
VLM_META = os.path.join(P.C.FROZEN, 'vlm_labels', 'train_meta_official_v3_vlm.pkl')
OUT = os.path.join(P.C.OUT, 'D_train')


def rd(arm, key):
    return cv2.imdecode(np.fromfile(os.path.join(IMG, arm, key + '.png'), np.uint8), cv2.IMREAD_UNCHANGED)


# ------------------------------------------------------------------ W5（s2_train.py）
W5_EPOCHS, W5_IPB, W5_LR, W5_WD = 14, 8, 3e-4, 1e-4
W5_POSW, W5_HMW, W5_HMPOSW, W5_CONS = 2.0, 0.5, 10.0, 1.0
W5_PER = dict(india=646 * 2, pvo=1300, pvd=1300)


def w5_module_mean(v, q):
    m = np.zeros(v.shape, np.uint8); cv2.fillPoly(m, [np.rint(R13.quad4(q)).astype(np.int32)], 1)
    s = v[m > 0]
    return float(s.mean()) if len(s) else 0.0


class W5Set(Dataset):
    def __init__(self, items, arm, seed, epoch, smoke=False):
        rng = np.random.default_rng(seed * 1000 + epoch)
        by = {d: [it for it in items if it['dom'] == d] for d in W5_PER}
        sel = []
        for d, n in W5_PER.items():
            z = by[d]; k = n if not smoke else 16
            idx = rng.choice(len(z), k, replace=k > len(z)); sel += [z[i] for i in idx]
        self.sel = [sel[i] for i in rng.permutation(len(sel))]
        self.arm, self.base = arm, seed * 100003 + epoch * 7919

    def __len__(self): return len(self.sel)

    def __getitem__(self, i):
        it = self.sel[i]; rng = np.random.default_rng(self.base + i)
        cv2.setNumThreads(1)
        v = rd(self.arm, it['key'])
        q, y = it['quads'], it['y']
        pos = np.flatnonzero(y); neg = np.flatnonzero(~y)
        pos = rng.permutation(pos)[:6]
        chosen = list(pos)
        if len(neg):
            nb = R13.neighbor_counts(q); means = np.array([w5_module_mean(v, x) for x in q[neg]])
            hard = neg[(means >= np.quantile(means, 0.75)) | (nb[neg] <= 2)]
            chosen += list(rng.choice(neg, min(2, len(neg)), replace=False))
            if len(hard): chosen += list(rng.choice(hard, min(2, len(hard)), replace=False))
            rest = np.setdiff1d(neg, chosen)
            k = 4 - (len(chosen) - len(pos))
            if k > 0 and len(rest): chosen += list(rng.choice(rest, min(k, len(rest)), replace=False))
        X1, X2, H, Y = [], [], [], []
        for m in chosen:
            qq = R13.jitter(q[m], rng); c, M = R13.w5_crop(v, qq); ht = R13.heat_target(it['boxes'], M)
            if rng.random() < 0.5: c, ht = c[:, ::-1], ht[:, ::-1]
            if rng.random() < 0.5: c, ht = c[::-1], ht[::-1]
            c = np.ascontiguousarray(c)
            X1.append(R13.w5_to_input(R13.present_aug(c, rng))); X2.append(R13.w5_to_input(R13.present_aug(c, rng)))
            H.append(np.ascontiguousarray(ht)); Y.append(float(y[m]))
        return np.stack(X1), np.stack(X2), np.stack(H), np.array(Y, np.float32)


def train_w5(arm, seed, smoke=False):
    out = os.path.join(OUT, 'w5', f'{arm}_s{seed}' + ('_smoke' if smoke else '')); os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    items = pickle.load(open(TM, 'rb'))
    dev = 'cuda'
    net = R13.W5Net(pretrained=True).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=W5_LR, weight_decay=W5_WD)
    epochs = W5_EPOCHS if not smoke else 1
    steps_per = math.ceil(sum(W5_PER.values()) / W5_IPB) if not smoke else math.ceil(48 / W5_IPB)
    total = epochs * steps_per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / steps_per) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler('cuda')
    posw = torch.tensor(W5_POSW, device=dev); hposw = torch.tensor(W5_HMPOSW, device=dev)
    for ep in range(epochs):
        dl = DataLoader(W5Set(items, arm, seed, ep, smoke), batch_size=W5_IPB, shuffle=False, num_workers=6, collate_fn=R13.collate, prefetch_factor=4)
        net.train(); t0 = time.time(); agg = np.zeros(4); n = 0
        for x1, x2, h, y in dl:
            x = torch.cat([x1, x2]).to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            h = torch.cat([h, h]).to(dev); yy = torch.cat([y, y]).to(dev)
            with torch.autocast('cuda'):
                lg, hm = net(x)
            lg, hm = lg.float(), hm.float()
            l_cls = F.binary_cross_entropy_with_logits(lg, yy, pos_weight=posw)
            l_hm = F.binary_cross_entropy_with_logits(hm, h, pos_weight=hposw)
            p = torch.sigmoid(lg); B = len(y); l_cons = ((p[:B] - p[B:]) ** 2).mean()
            loss = l_cls + W5_HMW * l_hm + W5_CONS * l_cons
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            agg += [loss.item(), l_cls.item(), l_hm.item(), l_cons.item()]; n += 1
        print(f'w5 {arm}_s{seed} ep {ep} loss {agg[0]/n:.4f} {time.time()-t0:.0f}s', flush=True)
    torch.save(dict(net=net.state_dict(), arm=arm, seed=seed), os.path.join(out, 'final.pt'))
    return out


# ------------------------------------------------------------------ R13（train_r13.py／train_r13_local.py）
class R13Set(Dataset):
    def __init__(self, items, arm, seed, epoch, target_hw, per_epoch, smoke=False, pos_k=5):
        rng = np.random.default_rng(seed * 1000 + epoch)
        by = {d: [it for it in items if it['dom'] == d] for d in per_epoch}
        sel = []
        for d, n in per_epoch.items():
            z = by[d]; k = n if not smoke else 16
            idx = rng.choice(len(z), k, replace=k > len(z))
            sel += [z[i] for i in idx]
        self.sel = [sel[i] for i in rng.permutation(len(sel))]
        self.arm = arm; self.base = seed * 100003 + epoch * 7919; self.target_hw = target_hw

    def __len__(self): return len(self.sel)

    def __getitem__(self, i):
        it = self.sel[i]; rng = np.random.default_rng(self.base + i)
        cv2.setNumThreads(1)
        v = rd(self.arm, it['key'])
        img_med, img_mad = R13.global_img_stats(v)
        q, y = it['quads'], it['y']
        pos = np.flatnonzero(y); neg = np.flatnonzero(~y)
        pos = rng.permutation(pos)[:5]
        chosen = list(pos)
        if len(neg):
            nb = R13.neighbor_counts(q)
            means = np.array([R13.fast_module_mean(v, x) for x in q[neg]])
            hard = neg[(means >= np.quantile(means, 0.75)) | (nb[neg] <= 2)]
            chosen += list(rng.choice(neg, min(2, len(neg)), replace=False))
            if len(hard):
                chosen += list(rng.choice(hard, min(2, len(hard)), replace=False))
            rest = np.setdiff1d(neg, chosen)
            k = 4 - (len(chosen) - len(pos))
            if k > 0 and len(rest):
                chosen += list(rng.choice(rest, min(k, len(rest)), replace=False))
        X1, X2, H, Y = [], [], [], []
        for m in chosen:
            qq = R13.jitter(q[m], rng)
            c, M = R13.crop_patch(v, qq)
            ht = R13.heat_target(it['boxes'], M)
            if rng.random() < 0.5: c, ht = c[:, ::-1], ht[:, ::-1]
            if rng.random() < 0.5: c, ht = c[::-1], ht[::-1]
            c = np.ascontiguousarray(c)
            X1.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            X2.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            H.append(np.ascontiguousarray(ht)); Y.append(float(y[m]))
        return np.stack(X1), np.stack(X2), np.stack(H), np.array(Y, np.float32)


def _train_loop(net, ema, opt, sched, dl_fn, epochs, amp_dtype, scaler, posw, hposw, tag, smoke_steps=None):
    dev = 'cuda'
    for ep in range(epochs):
        dl = dl_fn(ep); net.train(); t0 = time.time(); agg = np.zeros(4); n = 0
        for x1, x2, h, y in dl:
            x = torch.cat([x1, x2]).to(dev, non_blocking=True)
            h = torch.cat([h, h]).to(dev, non_blocking=True)
            yy = torch.cat([y, y]).to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=amp_dtype):
                lg, hm = net(x)
            lg = lg.float()
            l_cls = F.binary_cross_entropy_with_logits(lg, yy, pos_weight=posw)
            l_hm = F.binary_cross_entropy_with_logits(hm.float(), h, pos_weight=hposw) if hm is not None else torch.tensor(0.0, device=dev)
            p = torch.sigmoid(lg); B = len(y)
            l_cons = ((p[:B] - p[B:]) ** 2).mean()
            loss = l_cls + (R13.HM_W_LOSS * l_hm if hm is not None else 0.0) + R13.CONS_W * l_cons
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
            sched.step(); ema.update(net)
            agg += [loss.item(), l_cls.item(), l_hm.item(), l_cons.item()]; n += 1
            if smoke_steps and n >= smoke_steps:
                break
        print(f'{tag} ep {ep+1}/{epochs} loss={agg[0]/n:.4f} {time.time()-t0:.0f}s VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB', flush=True)


def train_r13(arch, arm, colab_mode, smoke=False):
    """colab_mode：train_r13.py 在 Colab T4 的設定（swin_small 原本如此）；否則 train_r13_local.py 的本機設定。"""
    seed = 0; cfg = R13.ARCH_CFG[arch]; tag = f'{arch}_{arm}_s{seed}'
    out = os.path.join(OUT, 'r13', tag + ('_smoke' if smoke else '')); os.makedirs(out, exist_ok=True)
    items = pickle.load(open(TM, 'rb'))
    torch.manual_seed(seed * 101 + 13); np.random.seed(seed * 101 + 13)
    if colab_mode:
        torch.backends.cudnn.benchmark = True
        per = dict(india=646 * 2, pvo=1300, pvd=1300); epochs = 18
        imgs_bs = max(3, cfg['imgs_bs'] // 2)           # T4（16 GB）自動減半
        amp_dtype = torch.float16; nw = min(8, os.cpu_count() or 4)
    else:
        torch.backends.cudnn.benchmark = False
        per = dict(india=646, pvo=750, pvd=750); epochs = 10
        imgs_bs = {'convnext_base': 3, 'convnext_small': 4, 'swin_base': 3, 'swin_small': 4, 'effnetv2_m': 4}[arch]
        amp_dtype = torch.bfloat16; nw = 4
    if smoke:
        epochs = 1
    net = R13.R13Net(arch, pretrained=True).to('cuda')       # timm ImageNet 預訓練（HF 快取）
    ema = R13.ModelEMA(net, decay=0.995)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=2e-4)
    steps_per = math.ceil(sum(per.values()) / imgs_bs) if not smoke else math.ceil(48 / imgs_bs)
    total = epochs * steps_per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps_per)) * 0.5 * (1.0 + math.cos(math.pi * min(s, total) / max(1, total))))
    scaler = torch.amp.GradScaler('cuda') if amp_dtype == torch.float16 else None
    posw = torch.tensor(R13.POSW, device='cuda'); hposw = torch.tensor(R13.HM_POSW, device='cuda')
    dl_fn = lambda ep: DataLoader(R13Set(items, arm, seed, ep, cfg['img_hw'], per, smoke=smoke), batch_size=imgs_bs, shuffle=False,
                                  num_workers=nw, collate_fn=R13.collate, pin_memory=True, prefetch_factor=2)
    _train_loop(net, ema, opt, sched, dl_fn, epochs, amp_dtype, scaler, posw, hposw, tag, smoke_steps=3 if smoke else None)
    torch.save(dict(net=net.state_dict(), ema=ema.ema.state_dict(), arch=arch, arm=arm, seed=seed, cfg=cfg), os.path.join(out, 'final.pt'))
    return out


# ------------------------------------------------------------------ VLM3（train_r20_vlm.py）
VLM_SAMPLING = dict(india=(492, 200), pvo=(258, 250), pvd=(304, 300))
FT_LR = {'swin_small': 5e-5, 'convnext_small': 6e-5, 'effnetv2_m': 6e-5}


class VLMSet(Dataset):
    def __init__(self, items, arm, seed, epoch, target_hw):
        rng = np.random.default_rng(seed * 1000 + epoch)
        sel = []
        for d, (n_pos, n_neg) in VLM_SAMPLING.items():
            d_items = [it for it in items if it['dom'] == d]
            pos_imgs = [it for it in d_items if np.asarray(it['y'], bool).any()]
            hn_imgs = [it for it in d_items if (not np.asarray(it['y'], bool).any()) and np.asarray(it.get('hard_neg', False), bool).any()]
            neg_imgs = [it for it in d_items if not np.asarray(it['y'], bool).any()]
            if pos_imgs:
                idx = rng.choice(len(pos_imgs), n_pos, replace=n_pos > len(pos_imgs)); sel += [pos_imgs[i] for i in idx]
            n_hn = int(n_neg * 0.75); n_gn = n_neg - n_hn
            if hn_imgs and n_hn > 0:
                idx = rng.choice(len(hn_imgs), n_hn, replace=n_hn > len(hn_imgs)); sel += [hn_imgs[i] for i in idx]
            if neg_imgs and n_gn > 0:
                idx = rng.choice(len(neg_imgs), n_gn, replace=n_gn > len(neg_imgs)); sel += [neg_imgs[i] for i in idx]
        self.sel = [sel[i] for i in rng.permutation(len(sel))]
        self.arm = arm; self.base = seed * 100003 + epoch * 7919; self.target_hw = target_hw

    def __len__(self): return len(self.sel)

    def __getitem__(self, i):
        it = self.sel[i]; rng = np.random.default_rng(self.base + i)
        cv2.setNumThreads(1)
        v = rd(self.arm, it['key'])
        img_med, img_mad = R13.global_img_stats(v)
        q = it['quads']; y = np.asarray(it['y'], bool)
        ign = np.asarray(it.get('ign', np.zeros(len(y), bool)), bool)
        hn = np.asarray(it.get('hard_neg', np.zeros(len(y), bool)), bool)
        pos = np.flatnonzero(y & (~ign)); valid_neg = np.flatnonzero((~y) & (~ign)); vlm_hn = np.flatnonzero(hn & (~y) & (~ign))
        pos = rng.permutation(pos)[:5]
        chosen = list(pos)
        neg_quota = 5 if len(pos) > 0 else 4
        picked_neg = []
        if len(vlm_hn):
            picked_neg += list(rng.choice(vlm_hn, min(3, len(vlm_hn)), replace=False))
        rem_neg = np.setdiff1d(valid_neg, picked_neg)
        if len(rem_neg) and len(picked_neg) < neg_quota:
            nb = R13.neighbor_counts(q)
            means = np.array([R13.fast_module_mean(v, x) for x in q[rem_neg]])
            hard = rem_neg[(means >= np.quantile(means, 0.75)) | (nb[rem_neg] <= 2)]
            need = neg_quota - len(picked_neg)
            if len(hard):
                picked_neg += list(rng.choice(hard, min(max(1, need // 2), len(hard)), replace=False))
            rest = np.setdiff1d(valid_neg, picked_neg)
            need2 = neg_quota - len(picked_neg)
            if need2 > 0 and len(rest):
                picked_neg += list(rng.choice(rest, min(need2, len(rest)), replace=False))
        chosen += picked_neg
        X1, X2, H, Y = [], [], [], []
        for m in chosen:
            qq = R13.jitter(q[m], rng)
            c, M = R13.crop_patch(v, qq)
            ht = R13.heat_target(it['boxes'], M) if y[m] else np.zeros((R13.HM_H, R13.HM_W), np.float32)
            if rng.random() < 0.5: c, ht = c[:, ::-1], ht[:, ::-1]
            if rng.random() < 0.5: c, ht = c[::-1], ht[::-1]
            c = np.ascontiguousarray(c)
            X1.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            X2.append(R13.to_input_5ch(R13.present_aug(c, rng), c, img_med, img_mad, rng=rng, target_hw=self.target_hw))
            H.append(np.ascontiguousarray(ht)); Y.append(1.0 if y[m] else 0.0)
        return np.stack(X1), np.stack(X2), np.stack(H), np.array(Y, np.float32)


def train_vlm3(arch, arm, init_dir=None, smoke=False):
    seed = 0; cfg = R13.ARCH_CFG[arch]; tag = f'{arch}_{arm}_s{seed}_vlm3'
    out = os.path.join(OUT, 'vlm3', tag + ('_smoke' if smoke else '')); os.makedirs(out, exist_ok=True)
    items = pickle.load(open(VLM_META, 'rb'))
    torch.manual_seed(seed * 137 + 3033); np.random.seed(seed * 137 + 3033)
    torch.backends.cudnn.benchmark = False
    imgs_bs = 4
    net = R13.R13Net(arch, pretrained=False).to('cuda')
    init_pt = os.path.join(init_dir, f'{arch}_{arm}_s0', 'final.pt') if init_dir else P.r13(arch, arm)
    ck0 = torch.load(init_pt, map_location='cpu', weights_only=False)
    net.load_state_dict(ck0['ema'] if 'ema' in ck0 else ck0['net'])
    ema = R13.ModelEMA(net, decay=0.992)
    opt = torch.optim.AdamW(net.parameters(), lr=FT_LR[arch], weight_decay=3e-4)
    steps_per = math.ceil(sum(a + b for a, b in VLM_SAMPLING.values()) / imgs_bs)
    epochs = 6 if not smoke else 1
    total = epochs * steps_per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps_per // 2)) * 0.5 * (1.0 + math.cos(math.pi * min(s, total) / max(1, total))))
    posw = torch.tensor(3.5, device='cuda'); hposw = torch.tensor(R13.HM_POSW, device='cuda')
    dl_fn = lambda ep: DataLoader(VLMSet(items, arm, seed + 88, ep, cfg['img_hw']), batch_size=imgs_bs, shuffle=False, num_workers=4,
                                  collate_fn=R13.collate, pin_memory=True, prefetch_factor=2)
    _train_loop(net, ema, opt, sched, dl_fn, epochs, torch.bfloat16, None, posw, hposw, tag, smoke_steps=3 if smoke else None)
    torch.save(dict(net=net.state_dict(), ema=ema.ema.state_dict(), arch=arch, arm=arm, seed=seed, cfg=cfg), os.path.join(out, 'final.pt'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('family', choices=['w5', 'r13', 'vlm3'])
    ap.add_argument('jobs', nargs='+')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--colab-mode', action='store_true')
    ap.add_argument('--init-dir', default=None)
    a = ap.parse_args()
    for j in a.jobs:
        t0 = time.time()
        if a.family == 'w5':
            arm, s = j.split(':'); out = train_w5(arm, int(s), a.smoke)
        elif a.family == 'r13':
            arch, arm = j.split(':'); out = train_r13(arch, arm, a.colab_mode or arch == 'swin_small', a.smoke)
        else:
            arch, arm = j.split(':'); out = train_vlm3(arch, arm, a.init_dir, a.smoke)
        info = dict(job=j, family=a.family, seconds=round(time.time() - t0, 1), torch_max_allocated_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1), smoke=a.smoke)
        json.dump(info, open(os.path.join(out, 'train_info.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('[train_long]', info, flush=True)


if __name__ == '__main__':
    main()
