# -*- coding: utf-8 -*-
r"""把三棵舊版面樹（src\C_raw\tree、frozen\C_raw、weights\C_raw）合成 out\C_raw\root（舊 AI-CUP 根目錄鏡像），
並把 root\work\baseline\aicup_pv_baseline\data 接到 P\data（junction），建立 ASCII 別名。
程式檔一律複製（修補版會覆蓋舊副本）；凍結檔與權重 >5 MB 用硬連結（唯讀使用，省空間），其餘複製。
冪等：已存在且大小相同的檔不重做（程式檔以內容判斷）。"""
import filecmp, os, shutil, subprocess

import paths as PT
import config

ROOT_REAL = os.path.join(PT.OUT_REAL, 'root')


def place(src, dst, link_ok):
    if os.path.exists(dst):
        if os.path.getsize(dst) == os.path.getsize(src) and (link_ok or filecmp.cmp(src, dst, shallow=False)):
            return 0
        os.remove(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if link_ok and os.path.getsize(src) > 5 * (1 << 20):
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)
    return 1


def main():
    PT.ensure_alias()
    n = 0
    for tree, link_ok in ((PT.TREE_FROZEN, True), (PT.TREE_W, True), (PT.TREE_CODE, False)):
        for dp, _, fs in os.walk(tree):
            for f in fs:
                s = os.path.join(dp, f)
                n += place(s, os.path.join(ROOT_REAL, os.path.relpath(s, tree)), link_ok)
    data = os.path.join(ROOT_REAL, 'work', 'baseline', 'aicup_pv_baseline', 'data')
    if not os.path.exists(data):
        os.makedirs(os.path.dirname(data), exist_ok=True)
        subprocess.run(['cmd', '/c', 'mklink', '/J', data, config.DATA], check=True, capture_output=True)
    for d in (r'work\mytools\runs', r'work\mytools\torch_home'):
        os.makedirs(os.path.join(ROOT_REAL, d), exist_ok=True)
    print('materialize: %d 檔新放置；ROOT（別名）= %s' % (n, PT.ROOT))


if __name__ == '__main__':
    main()
