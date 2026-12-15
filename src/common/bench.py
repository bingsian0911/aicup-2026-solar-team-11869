# -*- coding: utf-8 -*-
r"""GPU 工作的量測與互斥：
  with GpuRun('名稱', n_images=200) as g: ...推論...
進入時取得 GPU 檔案鎖（同時只跑一個 GPU 工作，量到的時間與顯存才乾淨），
量測：牆鐘秒數、每張平均、torch.cuda.max_memory_allocated / max_memory_reserved、
NVML 每 0.2 s 取樣的整卡已用顯存峰值（含其他程式的基線，另記基線）。
結果寫 out\B_regen_cache\_metrics\<名稱>.json。"""
import os, sys, json, time, threading
import lib
import portable
C = lib.C

LOCK = os.path.join(C.LOGS, 'gpu.lock')


def _gpu_name(torch):
    try:
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


class GpuRun:
    def __init__(self, name, n_images=None, outdir=None, lock=True):
        self.name, self.n = name, n_images
        self.outdir = outdir or os.path.join(C.cache_dir('regen'), '_metrics')
        self.lock = lock
        self.extra = {}

    def _sample(self):
        try:
            import pynvml
            pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop:
                u = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
                self.nv_peak = max(self.nv_peak, u)
                time.sleep(0.2)
        except Exception as e:  # noqa
            self.nv_err = repr(e)

    def __enter__(self):
        os.makedirs(C.LOGS, exist_ok=True)
        if self.lock:
            self._fh, self.lock_wait = portable.acquire(LOCK)
        import torch
        self.torch = torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        try:
            import pynvml
            pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.nv_base = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
        except Exception:
            self.nv_base = None
        self.nv_peak = self.nv_base or 0.0; self._stop = False; self.nv_err = None
        self._th = threading.Thread(target=self._sample, daemon=True); self._th.start()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        torch = self.torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sec = time.time() - self.t0
        self._stop = True; self._th.join(timeout=2)
        m = dict(name=self.name, seconds=round(sec, 2), n_images=self.n,
                 sec_per_image=round(sec / self.n, 4) if self.n else None,
                 torch_max_allocated_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
                 torch_max_reserved_MB=round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch.cuda.is_available() else None,
                 nvml_baseline_used_MB=round(self.nv_base, 1) if self.nv_base else None,
                 nvml_peak_used_MB=round(self.nv_peak, 1), nvml_error=self.nv_err,
                 gpu=_gpu_name(torch),
                 lock_wait_s=round(getattr(self, 'lock_wait', 0.0), 1), when=time.strftime('%Y-%m-%d %H:%M:%S'), **self.extra)
        os.makedirs(self.outdir, exist_ok=True)
        json.dump(m, open(os.path.join(self.outdir, self.name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('[bench]', json.dumps(m, ensure_ascii=False), flush=True)
        if self.lock:
            portable.release(self._fh)
        return False
