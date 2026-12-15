# -*- coding: utf-8 -*-
r"""診斷：R13 effnetv2_m G 灰階快取不逐位元一致的原因。取前 N 張測試灰階影像，在不同 cuDNN 設定下推論，與凍結快取同段比較。
用法：python src\B_infer\cls\probe_effnet.py [N=40] [ckpt=r13|vlm3]"""
import os, sys, json
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paths as P  # noqa: E402
import clslib as K  # noqa: E402
from run_all import Inputs  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    which = sys.argv[2] if len(sys.argv) > 2 else 'r13'
    ck = P.r13('effnetv2_m', 'G') if which == 'r13' else P.vlm3('effnetv2_m', 'G')
    frozen = np.load(os.path.join(P.C.F_CACHE, 'r13_effnetv2_m_G_s0_ema_test_gray_p.npy' if which == 'r13' else 'effnetv2_m_G_s0_vlm3_ema_test_gray_p.npy'))
    I = Inputs(); items = [(v, q) for _, v, q in I.gray[:n]]
    m = sum(len(q) for _, q in items); fz = frozen[:m]
    net, arch, arm, cfg = K.load_model(ck, use_ema=True)
    res = {}

    def run(tag):
        p = np.concatenate([K.infer_image_4tta(net, v, q, cfg['img_hw'], batch_size=64)[0] for v, q in items])
        d = np.abs(p - fz)
        res[tag] = dict(n_modules=int(m), n_diff=int((d > 0).sum()), max_abs=float(d.max()), median_abs=float(np.median(d)))
        print(tag, res[tag], flush=True)
        return p

    torch.backends.cudnn.benchmark = False
    a = run('default_1'); b = run('default_2')
    res['default_self_max_abs'] = float(np.abs(a - b).max())
    torch.backends.cudnn.deterministic = True
    run('cudnn_deterministic')
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = False
    run('cudnn_disabled')
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    run('cudnn_benchmark')
    torch.backends.cudnn.benchmark = False
    net, arch, arm, cfg = K.load_model(ck, use_ema=False)
    run('raw_net_weights_not_ema')
    # T 臂 R13 權重（排除權重檔誤置的可能）
    net, arch, arm, cfg = K.load_model(P.r13('effnetv2_m', 'T'), use_ema=True)
    run('r13_T_arm_ema_on_gray')
    os.makedirs(P.WORK, exist_ok=True)
    json.dump(res, open(os.path.join(P.WORK, f'probe_effnet_{which}.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
