# -*- coding: utf-8 -*-
"""（打包用，一次性）把模組分類器群的權重與 T 臂色盤 LUT 從歸檔複製進套件，寫 SHA。只讀歸檔。"""
import os, sys, csv, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paths as P  # noqa: E402
import lib  # noqa: E402

ARC = os.path.abspath(os.path.join(P.PKG, '..', '..'))
E = os.path.join(ARC, '05_實驗', 'cmd85')
COLAB = os.path.join(ARC, '08_雲端AI-Drive補收', '1_Colab訓練輸出', '20261201-R13_W5NEXT', 'runs')

W = []
for arm in ('G', 'T'):
    for s in (0, 1):
        W.append((P.w5(arm, s), os.path.join(E, 'W5', 'runs', f'{arm}_s{s}', 'final.pt'), f'W5 ResNet18 {arm} 臂 seed{s}（Colab T4 訓練）→ w5_{arm}_s{s}_test_prob.npy'))
for arch in ('swin_small', 'convnext_small', 'effnetv2_m'):
    for arm in ('G', 'T'):
        src = os.path.join(COLAB, f'{arch}_{arm}_s0', 'final.pt') if arch == 'swin_small' else os.path.join(E, 'R13_W5NEXT', 'runs_local', f'{arch}_{arm}_s0', 'final.pt')
        use = f'R13 {arch} {arm}（{"Colab T4" if arch == "swin_small" else "本機 3060"}）' + ('→ r13_*_G_s0_ema_test_gray_p.npy；VLM3 微調起點' if arm == 'G' else '→ VLM3 T 臂微調起點（D 用）')
        W.append((P.r13(arch, arm), src, use))
        W.append((P.vlm3(arch, arm), os.path.join(E, 'R20_OFFICIAL_RELABEL', 'runs_vlm', f'{arch}_{arm}_s0_vlm3', 'final.pt'),
                  f'VLM3 {arch} {arm}（本機 3060）→ {arch}_{arm}_s0_vlm3_ema_test_pseudo_p.npy' + ('、test_gray' if arm == 'G' else '')))
    W.append((P.r21(arch), os.path.join(E, 'R21_OFFICIAL_JOINT', 'runs', f'{arch}_G_offvlm', 'final.pt'), f'R21 {arch} G（本機 3060）→ r21_{arch}_G_test_pseudo_B_p.npy'))

FROZEN = [(P.LUT, os.path.join(ARC, '05_實驗', 'codex_rh7', 'frozen_lut.npz'),
           'codex_rh7 frozen_lut：target_curve 由 200 張測試偽彩色像素顏色統計（無標註）而來；T 臂色盤反解用。不可由本套件程式重生')]


def main():
    os.makedirs(P.W, exist_ok=True)
    rows = []
    for dst, src, use in W:
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        h = lib.sha256(dst); assert h == lib.sha256(src), dst
        rows.append(dict(file=os.path.relpath(dst, P.PKG), bytes=os.path.getsize(dst), sha256=h, source=os.path.relpath(src, ARC), used_for=use))
        print(os.path.basename(dst), h[:16], flush=True)
    with open(os.path.join(P.PKG, 'checksums', 'weights_cls.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fr = []
    for dst, src, note in FROZEN:
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        h = lib.sha256(dst); assert h == lib.sha256(src)
        assert h.lower() == P.LUT_SHA, h
        fr.append(dict(frozen=os.path.relpath(dst, P.C.FROZEN), bytes=os.path.getsize(dst), sha256=h, source=os.path.relpath(src, ARC), note=note))
    with open(os.path.join(P.PKG, 'checksums', 'frozen_sources_cls.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fr[0])); w.writeheader(); w.writerows(fr)


if __name__ == '__main__':
    main()
