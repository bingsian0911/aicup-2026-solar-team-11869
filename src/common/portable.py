# -*- coding: utf-8 -*-
"""跨平台小工具（Windows／Linux／Colab 皆可）：檔案鎖、目錄連結。"""
import os, sys, subprocess, time

if os.name == 'nt':
    import msvcrt

    def _try_lock(fh):
        fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(fh):
        fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def acquire(path, poll=2.0):
    """阻塞直到取得檔案鎖；回傳 (檔案物件, 等待秒數)。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, 'a+'); t = time.time()
    while True:
        try:
            _try_lock(fh); break
        except OSError:
            time.sleep(poll)
    return fh, time.time() - t


def release(fh):
    try:
        _unlock(fh)
    except OSError:
        pass
    fh.close()


def link_dir(dst, src):
    """建立目錄連結 dst → src：Windows 用 junction（不需系統管理員），其他系統用 symlink。"""
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', dst, src], check=True, capture_output=True)
    else:
        os.symlink(src, dst, target_is_directory=True)
