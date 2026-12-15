# -*- coding: utf-8 -*-
r"""C_raw 入口：從原始資料（官方測試影像＋凍結中間輸入＋權重）沿既有文件化的重現鏈重建 v139a，每段與上傳檔比對。

段（輸出都在 P\out\C_raw\，每段 log 在 P\logs\C_raw\）：
  s0  REPRO10 run_cpu_steps.py（CPU）                          v16 凍結偵測 → v52
  s1  pkg\run_repro_v2.py（GPU，經 tools\gpu_exec.py）          v52（本次 s0 輸出）→ v87f（另產 v80p、v88r 供 s2）
  s2  pkg_v3\run_repro_v3.py＋pkg_v4\run_repro_v4.py（CPU）     v87f（本次 s1）→ v94d…v101u → v103c → v105c
  s3  pkg_v8\run_repro_v8.py --mode chain（CPU，凍結 OBB 推論） v105c（本次 s2）→ v117 … v131a → v133a
  s4  REPRO9 v134a QUADREF（GPU，4 分片依序，經 gpu_exec）       v133a（本次 s3）→ v134a
  s5  REPRO9 v138a cand.py 0 1（CPU）                           v134a → v138a；兩種：doc＝依文件吃上傳 v134a；chain＝吃本次 s4 輸出
  s6  text_v139a.py（CPU）                                       v138a → v139a（hotspot 成因句刪「局部」二字）
用法：python run_all.py [--stages s0,s1,...] [--v134a-variant gpu|cpu]
結果表：out\C_raw\stages.json（每段：秒數、峰值 RAM、SHA、與上傳檔比對等級）。"""
import argparse, glob, json, os, shutil, subprocess, sys, threading, time

import paths as PT
import config

sys.path.insert(0, os.path.join(config.PKG, 'src', 'common'))
import compare_sub  # noqa: E402
import lib  # noqa: E402

UP = {  # 上傳檔（frozen\C_raw 內的副本，舊相對路徑）
    'v52': r'上傳\20261110-v52-v50灰階每張限2個hotspot-hotspot986\submission.json',
    'v87f': r'上傳\20261118-v87f-v86e加偽彩色panel精修\submission.json',
    'v105c': r'上傳\20261119-v105c-v101u加v103c刪crack25\submission.json',
    'v133a': r'上傳\20261125-v133a-診斷-v131a加角點融合與IoMin去重515框\submission.json',
    'v134a': r'上傳\20261126-v134a-診斷-v133a加QUADREF四角精修\submission.json',
    'v138a': r'上傳\20261127-v138a-診斷-v134a加EOBIG-MS角點融合EOpanel\submission.json',
    'v139a': r'上傳\20261127-v139a-診斷-v138a成因句刪局部二字\submission.json',
}
OUT = PT.OUT                          # 經 ASCII 別名
LOG = PT.LOGS_REAL
STAGES_JSON = os.path.join(PT.OUT_REAL, 'stages.json')
GPU_EXEC = os.path.join(config.PKG, 'tools', 'gpu_exec.py')


def up(v):
    return os.path.join(PT.TREE_FROZEN, UP[v])


def base_env(**kw):
    e = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', C_RAW_ROOT=PT.ROOT, AICUP_ROOT=PT.ROOT, AICUP_DATA=PT.DATA,
             C_RAW_MAKE_SUBMISSION=config.MAKE_SUBMISSION, C_RAW_TEST_IMAGES_CSV=config.TEST_IMAGES_CSV)
    e.update({k: str(v) for k, v in kw.items()})
    return e


class Peak:
    """以 psutil 每 0.5 s 取樣子程序樹 RSS 總和的峰值（MB）。"""
    def __init__(self, pid):
        import psutil
        self.p, self.peak, self.stop = psutil.Process(pid), 0.0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        import psutil
        while not self.stop:
            try:
                ps = [self.p] + self.p.children(recursive=True)
                self.peak = max(self.peak, sum(x.memory_info().rss for x in ps if x.is_running()) / 2**20)
            except psutil.Error:
                pass
            time.sleep(0.5)


def sh(name, cmd, env, cwd=None):
    os.makedirs(LOG, exist_ok=True)
    lp = os.path.join(LOG, name + '.log')
    t0 = time.time()
    with open(lp, 'a', encoding='utf-8', errors='replace') as f:
        f.write('\n==== %s\nCMD: %s\nCWD: %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), ' '.join(map(str, cmd)), cwd)); f.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        pk = Peak(p.pid)
        rc = p.wait(); pk.stop = True
        dt = time.time() - t0
        f.write('\nEXIT %d  %.1f s  peakRSS %.0f MB\n' % (rc, dt, pk.peak))
    print('[%s] rc=%d %.0fs peak %.0f MB  log %s' % (name, rc, dt, pk.peak, lp), flush=True)
    return dict(name=name, rc=rc, seconds=round(dt, 1), peak_rss_mb=round(pk.peak))


def gpu(name, cmd, env, cwd=None):
    return sh(name, [PT.PY, GPU_EXEC, name, os.path.join(LOG, 'gpu_metrics'), '--'] + list(map(str, cmd)), env, cwd)


def record(stage, version, out_file, runs, ref=None, extra=None):
    res = dict(stage=stage, version=version, out=out_file, runs=runs, seconds=round(sum(r['seconds'] for r in runs), 1),
               peak_rss_mb=max([r.get('peak_rss_mb', 0) for r in runs] or [0]), when=time.strftime('%Y-%m-%d %H:%M:%S'))
    if out_file and os.path.exists(out_file):
        ref = ref or up(version)
        c = compare_sub.compare(out_file, ref)
        res.update(sha256=c['sha_a'], ref_sha256=c['sha_b'], level=c['level'], min_iou=c.get('min_iou'),
                   cmp={k: v for k, v in c.items() if k not in ('sha_a', 'sha_b')})
        rc, txt = lib.official_check(out_file)
        res['official_check_rc'] = rc
    else:
        res.update(level='未產生')
    if extra:
        res.update(extra)
    allr = json.load(open(STAGES_JSON, encoding='utf-8')) if os.path.exists(STAGES_JSON) else {}
    allr['%s:%s' % (stage, version)] = res
    json.dump(allr, open(STAGES_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print('==> %s %s level=%s sha=%s min_iou=%s' % (stage, version, res.get('level'), str(res.get('sha256'))[:16], res.get('min_iou')), flush=True)
    return res


def put(src, version):
    dst = os.path.join(PT.OUT_REAL, version + '.json')
    shutil.copyfile(src, dst)
    return dst


# ---------------------------------------------------------------- 各段
def s0():
    subprocess.run([PT.PY, os.path.join(os.path.dirname(__file__), 'materialize.py')], check=True, env=base_env())
    r10 = os.path.join(PT.ROOT, 'work', 'repro', 'REPRO10')
    r = sh('s0_repro10', [PT.PY, '-u', os.path.join(r10, 'run_cpu_steps.py')], base_env(), cwd=r10)
    out = os.path.join(r10, 'w', 'runs', 'v17', 'sub_v52_g2.json')
    o = put(out, 'v52') if os.path.exists(out) else None
    summ = json.load(open(os.path.join(r10, 'out', 'summary_cpu_steps.json'), encoding='utf-8'))
    record('s0', 'v52', o, [r], extra=dict(repro10_steps=[{k: x[k] for k in ('step', 'desc', 'level', 'seconds')} for x in summ]))


def s1():
    d = os.path.join(OUT, 's1')
    env = base_env(AICUP_OUT=d, AICUP_DEVICE='cuda:0', C_RAW_V52=os.path.join(OUT, 'v52.json'))
    pkg = os.path.join(PT.ROOT, 'work', 'repro', 'pkg')
    st = 'v59,v61t,v74t,v76t,v77t,v78t,v79t,v82h,v81g,v83c,v84s,v85c,v86e,v80p,v87f,v88r'
    r = gpu('s1_run_repro_v2', [PT.PY, '-u', '-W', 'ignore', os.path.join(pkg, 'run_repro_v2.py'), '--stages', st, '--keep-going'], env, cwd=pkg)
    run = sorted(glob.glob(os.path.join(d, 'run_*')))[-1]
    for v in ('v80p', 'v88r'):
        p = os.path.join(run, v, 'submission.json')
        if os.path.exists(p):
            put(p, v)
    rep = json.load(open(os.path.join(run, 'report.json'), encoding='utf-8'))
    steps = [{k: x.get(k) for k in ('stage', 'ok', 'sha16', 'std_sha16', 'max_point_diff', 'seconds')} for x in rep if 'stage' in x]
    p = os.path.join(run, 'v87f', 'submission.json')
    record('s1', 'v87f', put(p, 'v87f') if os.path.exists(p) else None, [r], extra=dict(run=run, v2_steps=steps))


def s2():
    d = os.path.join(OUT, 's2')
    env = base_env(AICUP_DEVICE='cpu', AICUP_NPROC='2', CUDA_VISIBLE_DEVICES='-1', C_RAW_V87F=os.path.join(OUT, 'v87f.json'),
                   C_RAW_V88R=os.path.join(OUT, 'v88r.json'), C_RAW_V80P=os.path.join(OUT, 'v80p.json'), C_RAW_CHAIN='1')
    p3 = os.path.join(PT.ROOT, 'work', 'repro', 'pkg_v3'); p4 = os.path.join(PT.ROOT, 'work', 'repro', 'pkg_v4')
    env3 = dict(env, AICUP_OUT=os.path.join(d, 'v3'))
    r1 = sh('s2_run_repro_v3', [PT.PY, '-u', '-W', 'ignore', os.path.join(p3, 'run_repro_v3.py')], env3, cwd=p3)
    v3run = sorted(glob.glob(os.path.join(d, 'v3', 'run_*')))[-1]
    env4 = dict(env, AICUP_OUT=os.path.join(d, 'v4'))
    r2 = sh('s2_run_repro_v4', [PT.PY, '-u', '-W', 'ignore', os.path.join(p4, 'run_repro_v4.py'), '--v3-run', v3run], env4, cwd=p4)
    v4run = sorted(glob.glob(os.path.join(d, 'v4', 'run_*')))[-1]
    rep3 = json.load(open(os.path.join(v3run, 'report.json'), encoding='utf-8'))
    rep4 = json.load(open(os.path.join(v4run, 'report.json'), encoding='utf-8'))
    p = os.path.join(v4run, 'v105c', 'submission.json')
    record('s2', 'v105c', put(p, 'v105c') if os.path.exists(p) else None, [r1, r2],
           extra=dict(v3_run=v3run, v4_run=v4run, v3_steps=rep3.get('steps'), v4_steps=[{k: s.get(k) for k in ('step', 'bitwise', 'sha16', 'std_sha16')} for s in rep4.get('steps', [])]))


def s3():
    d = os.path.join(OUT, 's3'); work = os.path.join(d, 'v8work')
    cache = os.path.join(work, 'v133a_infer', 'cache_test'); os.makedirs(cache, exist_ok=True)
    for dom in ('EO', 'IR'):   # 文件化的純 CPU 模式：凍結 GPU 推論快取放進 <work>\v133a_infer\cache_test\
        src = os.path.join(PT.ROOT, 'work', 'repro', 'DRILL', 'v8work', 'v133a_infer', 'cache_test', dom + '.pkl')
        if not os.path.exists(os.path.join(cache, dom + '.pkl')):
            shutil.copyfile(src, os.path.join(cache, dom + '.pkl'))
    p8 = os.path.join(PT.ROOT, 'work', 'repro', 'pkg_v8')
    env = base_env(AICUP_OUT=os.path.join(d, 'out'), AICUP_ASSETS_V8=os.path.join(p8, 'assets_v8'), CUDA_VISIBLE_DEVICES='-1')
    r = sh('s3_run_repro_v8', [PT.PY, '-u', '-W', 'ignore', os.path.join(p8, 'run_repro_v8.py'), '--mode', 'chain', '--start', os.path.join(OUT, 'v105c.json'),
                               '--v133a-work', work, '--v133a-shards', '1'], env, cwd=p8)
    run = sorted(glob.glob(os.path.join(d, 'out', 'run_*')))[-1]
    rep = json.load(open(os.path.join(run, 'report.json'), encoding='utf-8'))
    steps = {k: {x: v.get(x) for x in ('level', 'sha256', 'std_sha256', 'counts', 'seconds')} for k, v in rep['stages'].items()}
    p = os.path.join(run, 'chain', 'v133a', 'submission.json')
    record('s3', 'v133a', put(p, 'v133a') if os.path.exists(p) else None, [r], extra=dict(run=run, v8_steps=steps))


def s4(variant='gpu', base_variant='chain'):
    """v133a → v134a。variant＝gpu（REPRO9 v134a_gpu，文件 A）或 cpu（REPRO9 v134a，文件 B⁻）。
    base_variant＝chain（吃本次 s3 的 v133a）或 doc（吃上傳 v133a）。"""
    tag = 's4_%s_%s' % (variant, base_variant)
    d = os.path.join(OUT, tag); qwork = os.path.join(d, 'qwork'); os.makedirs(os.path.join(qwork, 'out'), exist_ok=True)
    src_q = os.path.join(PT.ROOT, 'work', 'repro', 'REPRO9', 'v134a_gpu', 'qwork')
    for f in ('協定.md', '協定.sha256.txt', os.path.join('out', 'summary.json')):
        shutil.copyfile(os.path.join(src_q, f), os.path.join(qwork, f))
    base = os.path.join(OUT, 'v133a.json') if base_variant == 'chain' else up('v133a')
    env = base_env(C_RAW_QWORK=qwork, C_RAW_V133A=base, C_RAW_V134A_OUTD=os.path.join(d, 'out'), QUADREF_THREADS='3' if variant == 'gpu' else '6')
    rdir = os.path.join(PT.ROOT, 'work', 'repro', 'REPRO9')
    runs = []
    for i in range(4):
        if os.path.exists(os.path.join(qwork, 'test_res', 'shard%d.pkl' % i)):
            continue
        if variant == 'gpu':
            runs.append(gpu('%s_shard%d' % (tag, i), [PT.PY, '-u', '-W', 'ignore', os.path.join(rdir, 'v134a_gpu', 'run_test_gpu.py'), i, 4], env, cwd=d))
        else:
            runs.append(sh('%s_shard%d' % (tag, i), [PT.PY, '-u', '-W', 'ignore', os.path.join(rdir, 'v134a', 'run_test_cpu.py'), i, 4], dict(env, CUDA_VISIBLE_DEVICES='-1'), cwd=d))
    out = os.path.join(d, 'out', 'submission.json')
    if not os.path.exists(out):
        runs.append(sh(tag + '_build', [PT.PY, '-u', '-W', 'ignore', os.path.join(rdir, 'v134a_gpu', 'build_v134a_repro9.py')], env, cwd=d))
    name = 'v134a' if (variant, base_variant) == ('gpu', 'chain') else 'v134a_%s_%s' % (variant, base_variant)
    record(tag, 'v134a', put(out, name) if os.path.exists(out) else None, runs, ref=up('v134a'), extra=dict(input_v133a=base))


def s5(base_variant):
    """v134a → v138a。doc：依文件，底版＝上傳 v134a（cc_common 核對 SHA）；chain：底版＝本次 s4 輸出（SHA 核對改為記錄）。"""
    tag = 's5_' + base_variant
    d = os.path.join(OUT, tag); os.makedirs(os.path.join(d, 'cache'), exist_ok=True)
    src = os.path.join(PT.ROOT, 'work', 'repro', 'REPRO9', 'v138a')
    for f in ('cand.py', 'msfuse.py', '第二段協定.md', '第二段協定.sha256.txt'):
        shutil.copyfile(os.path.join(src, f), os.path.join(d, f))
    env = base_env(CUDA_VISIBLE_DEVICES='')
    if base_variant == 'chain':
        env.update(C_RAW_V134A=os.path.join(OUT, 'v134a.json'), C_RAW_V134A_RECORD_SHA_ONLY='1')
    r = sh(tag + '_cand', [PT.PY, '-W', 'ignore', '-u', os.path.join(d, 'cand.py'), '0', '1'], env, cwd=d)
    out = os.path.join(d, 'cand', 's0', 'submission.json')
    name = 'v138a' if base_variant == 'chain' else 'v138a_doc'
    record(tag, 'v138a', put(out, name) if os.path.exists(out) else None, [r],
           extra=dict(input_v134a=env.get('C_RAW_V134A', up('v134a'))))


def s6(src_name='v138a'):
    tag = 's6_from_' + src_name
    out = os.path.join(PT.OUT_REAL, 'v139a.json' if src_name == 'v138a' else 'v139a_from_%s.json' % src_name)
    r = sh(tag, [PT.PY, '-u', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'text_v139a.py'),
                 os.path.join(PT.OUT_REAL, src_name + '.json'), out], base_env())
    record(tag, 'v139a', out if os.path.exists(out) else None, [r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='s0,s1,s2,s3,s4,s5,s6')
    a = ap.parse_args()
    PT.ensure_alias()
    os.makedirs(PT.OUT_REAL, exist_ok=True)
    for s in a.stages.split(','):
        print('#### stage', s, time.strftime('%H:%M:%S'), flush=True)
        if s == 's0': s0()
        elif s == 's1': s1()
        elif s == 's2': s2()
        elif s == 's3': s3()
        elif s == 's4': s4('gpu', 'chain')
        elif s == 's4cpu': s4('cpu', 'chain')
        elif s == 's4doc': s4('gpu', 'doc')
        elif s == 's5': s5('chain'); s5('doc')
        elif s == 's5chain': s5('chain')
        elif s == 's5doc': s5('doc')
        elif s == 's6': s6('v138a')
        elif s == 's6doc': s6('v138a_doc')
        else:
            raise SystemExit('未知段 ' + s)


if __name__ == '__main__':
    main()
