# -*- coding: utf-8 -*-
r"""把重訓得到的權重換進 weights/（同名覆蓋），原檔先移到 weights/_original/ 備份；可還原。
用法：
  python tools/swap_weights.py <新權重檔> <weights 內的目標相對路徑>     例：
  python tools/swap_weights.py out/D_train/yolo/b5_vlm_s0/weights/last.pt yolo/b5_vlm_s0_last.pt
  python tools/swap_weights.py out/D_train/r21/effnetv2_m/final.pt cls/r21_effnetv2_m_G_offvlm.pt
  python tools/swap_weights.py --restore yolo/b5_vlm_s0_last.pt          （換回原檔）
每次換檔記一行到 weights/_original/swap_log.csv（時間、目標、新舊 SHA-256）。
換檔後重跑 B（python src/B_infer/run_B_all.py）即以新權重產生測試快取，再以 regen 模式重跑 A 鏈。"""
import os, sys, shutil, hashlib, time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(PKG, 'weights')
BK = os.path.join(W, '_original')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest().upper()


def main():
    a = sys.argv[1:]
    if a and a[0] == '--restore':
        rel = a[1]; dst = os.path.join(W, rel); bk = os.path.join(BK, rel)
        if not os.path.exists(bk):
            raise SystemExit('沒有備份：' + bk)
        shutil.copy2(bk, dst); os.remove(bk)
        print('已還原', rel, sha(dst)); return
    src, rel = a[0], a[1]
    dst = os.path.join(W, rel); bk = os.path.join(BK, rel)
    if not os.path.exists(dst):
        raise SystemExit('weights 內沒有這個目標檔：' + dst)
    old = sha(dst)
    if not os.path.exists(bk):
        os.makedirs(os.path.dirname(bk), exist_ok=True)
        shutil.move(dst, bk)
    shutil.copy2(src, dst)
    new = sha(dst)
    os.makedirs(BK, exist_ok=True)
    with open(os.path.join(BK, 'swap_log.csv'), 'a', encoding='utf-8') as f:
        f.write('%s,%s,%s,%s,%s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), rel, src, old, new))
    print('已換入', rel, 'old', old[:16], 'new', new[:16], '（原檔備份在 weights/_original/）')


if __name__ == '__main__':
    main()
