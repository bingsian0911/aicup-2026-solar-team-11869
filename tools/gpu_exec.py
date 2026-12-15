# -*- coding: utf-8 -*-
r"""取得 GPU 檔案鎖後執行一個外部命令，量測牆鐘時間與 NVML 整卡顯存峰值，寫 <metrics_dir>/<name>.json。
用法：python tools/gpu_exec.py <name> <metrics_dir> -- <命令與參數...>
（訓練或不便改寫的子程序用這支包起來；同一時間只有一個 GPU 工作。Windows／Linux 皆可。）"""
import os, sys, json, time, threading, subprocess

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, 'src', 'common'))
import portable  # noqa: E402
LOCK = os.path.join(PKG, 'logs', 'gpu.lock')


def main():
    name, mdir = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index('--') + 1:]
    os.makedirs(mdir, exist_ok=True)
    fh, wait = portable.acquire(LOCK, poll=5)
    import pynvml
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    base = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    st = {'peak': base, 'stop': False}

    def samp():
        while not st['stop']:
            st['peak'] = max(st['peak'], pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20); time.sleep(0.5)
    th = threading.Thread(target=samp, daemon=True); th.start()
    t0 = time.time()
    rc = subprocess.call(cmd)
    sec = time.time() - t0
    st['stop'] = True; th.join(timeout=2)
    m = dict(name=name, cmd=cmd, returncode=rc, seconds=round(sec, 1), nvml_baseline_used_MB=round(base, 1),
             nvml_peak_used_MB=round(st['peak'], 1), lock_wait_s=round(wait, 1), when=time.strftime('%Y-%m-%d %H:%M:%S'),
             gpu=pynvml.nvmlDeviceGetName(h))
    json.dump(m, open(os.path.join(mdir, name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[gpu_exec]', json.dumps(m, ensure_ascii=False), flush=True)
    portable.release(fh)
    sys.exit(rc)


if __name__ == '__main__':
    main()
