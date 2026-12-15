# -*- coding: utf-8 -*-
r"""D：重訓佇列（依序；每項一個 log：logs/D_<名稱>.log；狀態寫 out/D_train/queue_status.json）。
  --set short（預設）：OFF_RGB_YOLO11m、b5_vlm_s0、w4m_vlm_s0、R21 ×3（較短，各自與原權重的測試輸出比對）
  --set long         ：P_full、W5 ×4、R13 ×6、VLM3 ×6、codex_rh7、B5 五種子（數小時到十幾小時）
  --set all          ：short 再 long
GPU 互斥：train_yolo.py 內部自取 GPU 鎖；其餘經 tools/gpu_exec.py 取鎖（同一時間只有一個 GPU 工作）。
用法：python tools/run_D_queue.py [--set short|long|all] [--only 名稱,名稱]"""
import os, sys, json, time, subprocess, argparse

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
M = os.path.join('out', 'D_train', '_metrics')
GE = [PY, os.path.join('tools', 'gpu_exec.py')]


def j(*a):
    return os.path.join(*a)


SHORT = [
    ('off_rgb', [PY, '-u', j('src', 'D_train', 'yolo', 'train_yolo.py'), 'off_rgb']),
    ('b5_vlm', [PY, '-u', j('src', 'D_train', 'yolo', 'train_yolo.py'), 'b5_vlm']),
    ('w4m_vlm', [PY, '-u', j('src', 'D_train', 'yolo', 'train_yolo.py'), 'w4m_vlm']),
    ('r21', GE + ['d_r21', M, '--', PY, '-u', j('src', 'D_train', 'cls', 'train_r21.py'), 'effnetv2_m', 'swin_small', 'convnext_small']),
]
LONG = [
    ('p_full', GE + ['train_P_full', M, '--', PY, '-u', j('src', 'D_train', 'P_full', 'train_p_full.py')]),
    ('w5', GE + ['d_w5', M, '--', PY, '-u', j('src', 'D_train', 'cls', 'train_long.py'), 'w5', 'G:0', 'G:1', 'T:0', 'T:1']),
    ('r13', GE + ['d_r13', M, '--', PY, '-u', j('src', 'D_train', 'cls', 'train_long.py'), 'r13', 'effnetv2_m:G', 'effnetv2_m:T', 'convnext_small:G', 'convnext_small:T']),
    ('r13_swin', GE + ['d_r13s', M, '--', PY, '-u', j('src', 'D_train', 'cls', 'train_long.py'), 'r13', 'swin_small:G', 'swin_small:T']),
    ('vlm3', GE + ['d_vlm3', M, '--', PY, '-u', j('src', 'D_train', 'cls', 'train_long.py'), 'vlm3', 'swin_small:G', 'swin_small:T',
                   'convnext_small:G', 'convnext_small:T', 'effnetv2_m:G', 'effnetv2_m:T']),
    ('rh7', [PY, '-u', j('src', 'D_train', 'yolo', 'train_b5_long.py'), 'rh7']),
] + [('b5_seed%d' % s, [PY, '-u', j('src', 'D_train', 'yolo', 'train_b5_long.py'), 'b5', str(s)]) for s in range(5)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='short'); ap.add_argument('--only', default='')
    a = ap.parse_args()
    q = {'short': SHORT, 'long': LONG, 'all': SHORT + LONG}[a.set]
    if a.only:
        keep = a.only.split(','); q = [x for x in q if x[0] in keep]
    st_path = j(PKG, 'out', 'D_train', 'queue_status.json')
    os.makedirs(os.path.dirname(st_path), exist_ok=True)
    st = json.load(open(st_path, encoding='utf-8')) if os.path.exists(st_path) else {}
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    for name, cmd in q:
        lp = j(PKG, 'logs', 'D_%s.log' % name)
        st[name] = dict(status='running', start=time.strftime('%Y-%m-%d %H:%M:%S'), log=os.path.relpath(lp, PKG), cmd=cmd[1:])
        json.dump(st, open(st_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        t = time.time()
        with open(lp, 'a', encoding='utf-8', errors='replace') as f:
            rc = subprocess.call(cmd, cwd=PKG, env=env, stdout=f, stderr=subprocess.STDOUT)
        st[name].update(status='done' if rc == 0 else 'failed', rc=rc, seconds=round(time.time() - t, 1), end=time.strftime('%Y-%m-%d %H:%M:%S'))
        json.dump(st, open(st_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(name, st[name]['status'], st[name]['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
