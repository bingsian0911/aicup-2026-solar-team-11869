# -*- coding: utf-8 -*-
r"""從封存（唯讀）把 C_raw 需要的程式、凍結輸入、權重複製進套件，並寫 SHA256 清單。
程式 → src\C_raw\tree\<舊相對路徑>；凍結輸入／比對用上傳檔 → frozen\C_raw\<舊相對路徑>；權重 → weights\C_raw\<舊相對路徑>。
舊相對路徑 `上傳\X` 對應封存 `02_上傳紀錄\X`；`work\X` 對應 `05_實驗\X`。
已存在且 SHA 相同的檔不重複複製；程式樹中已被修補的檔（PATCHED）不覆蓋。
用法：python collect.py [--extra 舊相對路徑 kind ...]"""
import csv, glob, hashlib, os, shutil, sys

import paths as PT

U = {  # 比對／輸入用的上傳檔（舊相對路徑）
    'v52': r'上傳\20261110-v52-v50灰階每張限2個hotspot-hotspot986\submission.json',
    'v87f': r'上傳\20261118-v87f-v86e加偽彩色panel精修\submission.json',
    'v105c': r'上傳\20261119-v105c-v101u加v103c刪crack25\submission.json',
    'v133a': r'上傳\20261125-v133a-診斷-v131a加角點融合與IoMin去重515框\submission.json',
    'v134a': r'上傳\20261126-v134a-診斷-v133a加QUADREF四角精修\submission.json',
    'v137c_dir': None,
    'v138a': r'上傳\20261127-v138a-診斷-v134a加EOBIG-MS角點融合EOpanel\submission.json',
    'v139a': r'上傳\20261127-v139a-診斷-v138a成因句刪局部二字\submission.json',
}

# 被修補過的程式（collect 不覆蓋；修補內容見 logs\C_raw_notes.md）
PATCHED = {
    r'work\repro\REPRO10\run_cpu_steps.py', r'work\repro\pkg\run_repro_v2.py', r'work\repro\pkg_v3\run_repro_v3.py',
    r'work\repro\pkg_v4\run_repro_v4.py', r'work\repro\REPRO9\v134a_gpu\run_test_gpu.py', r'work\repro\REPRO9\v134a\run_test_cpu.py',
    r'work\repro\REPRO9\v134a_gpu\build_v134a_repro9.py', r'work\repro\REPRO9\v138a\msfuse.py', r'work\cmd85\R5\EOBIG\cand_crack\cc_common.py',
}

REGEN = {"test_rule_scores.pkl", "test_scene_clusters.pkl", "test_module_feats.npy", "test_module_dom.npy",
         "test_module_p.pkl", "test_module_pcal.pkl", "test_module_pcal_rel.pkl", "module_clf.pkl"}


def rules():
    """回傳 [(舊相對路徑, kind)]，kind ∈ code／frozen／weights。"""
    L = []
    A = lambda rel, kind: L.append((rel, kind))

    def G(pattern, kind, maxsize=None, exclude=()):
        base = PT.old2arch(pattern)
        for p in sorted(glob.glob(base, recursive=True)):
            if not os.path.isfile(p):
                continue
            if maxsize and os.path.getsize(p) > maxsize:
                continue
            if os.path.basename(p) in exclude:
                continue
            top = 'work' if p.startswith(os.path.join(PT.ARCHIVE, '05_實驗')) else '上傳'
            root = os.path.join(PT.ARCHIVE, PT.OLD2ARCH[top])
            L.append((top + '\\' + os.path.relpath(p, root), kind))

    # ---- 段 0：REPRO10（v16→v52）
    A(r'work\repro\REPRO10\run_cpu_steps.py', 'code'); A(r'work\repro\REPRO10\cmp_tool.py', 'code')
    G(r'work\repro\REPRO10\code\*.py', 'code')
    A(r'work\repro\REPRO10\README_重現步0.md', 'code')
    G(r'work\mytools\*.py', 'code')
    for p in sorted(glob.glob(PT.old2arch(r'work\mytools\*'))):     # 同 run_cpu_steps.setup：<=10 MB 的非程式檔
        if os.path.isfile(p) and not p.endswith('.py') and os.path.getsize(p) <= 10 * (1 << 20):
            A('work\\mytools\\' + os.path.basename(p), 'frozen')
    A(r'work\mytools\hot_resnet_full.pt', 'weights')
    G(r'work\mytools\torch_home\**\*', 'weights')
    for d in ('ir_all', 'eo_all', 'ext_hsd'):
        A(r'work\mytools\runs\obb\runs\%s\weights\best.pt' % d, 'weights')
    A(r'work\baseline\aicup_pv_baseline\pipeline.py', 'code')
    G(r'work\baseline\aicup_pv_baseline\reason\*.py', 'code')
    for f in ('detections.json', 'submission.json', r'sft_data\candidates.json'):
        A(r'work\baseline\aicup_pv_baseline\outputs' + '\\' + f, 'frozen')
    G(r'work\baseline\aicup_pv_baseline\weights\qwen_reason\*', 'weights')
    for p in sorted(glob.glob(PT.old2arch(r'work\runs\*'))):         # 同 setup：work\runs 頂層 <20 MB（不含重生集合與 log）
        f = os.path.basename(p)
        if os.path.isfile(p) and f not in REGEN and not f.endswith('.log') and os.path.getsize(p) < 20 * (1 << 20):
            A('work\\runs\\' + f, 'frozen')
    for f in REGEN:                                                   # 重生集合：只作比對參考
        A('work\\runs\\' + f, 'frozen')
    for f in ('dets0', 'dets_prop', 'dets', 'sub_reason', 'submission', 'dets_prop_r04'):
        A(r'work\runs\v16\%s.json' % f, 'frozen')
    for f in ('ir_saturation', 'ext_hsd_test_scores', 'sub_a', 'sub_u', 'sub_v18', 'sub_v22', 'crack_uncovered', 'sub_v24',
              'sub_v24_c04', 'sub_v28', 'sub_v30', 'sub_v50_raw', 'sub_v50', 'sub_v52_g2'):
        A(r'work\runs\v17\%s.json' % f, 'frozen')
    A(r'work\runs\v3\ctx\sub_ctx.json', 'frozen'); A(r'work\runs\v6\sub_reason.json', 'frozen')
    A(r'work\repro_v52\manifest_sha256.csv', 'frozen')

    # ---- 段 1：pkg v2（v52→v87f）
    A(r'work\repro\pkg\run_repro_v2.py', 'code'); A(r'work\repro\pkg\README_v2.md', 'code')
    G(r'work\repro\pkg\vendor\*.py', 'code')
    G(r'work\repro\pkg\assets\*', 'frozen')
    with open(PT.old2arch(r'work\repro\pkg\assets\assets_manifest_v2.csv'), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rel = r['local_relpath']
            if not rel or r['key'].startswith('pre_') or r['key'] == 'test_images':
                continue
            A(rel, 'weights' if rel.endswith('.pt') else 'frozen')

    # ---- 段 2：pkg v3／v4（v87f→v105c）
    A(r'work\repro\pkg_v3\run_repro_v3.py', 'code'); A(r'work\repro\pkg_v3\結果.md', 'code')
    A(r'work\repro\pkg_v4\run_repro_v4.py', 'code'); A(r'work\repro\pkg_v4\結果.md', 'code')
    A(r'work\repro\pkg_v3\assets\assets_manifest_v3.csv', 'frozen')
    G(r'work\repro\pkg_v4\assets\*', 'frozen')
    for man in (r'work\repro\pkg_v3\assets\assets_manifest_v3.csv', r'work\repro\pkg_v4\assets\assets_manifest_v4.csv'):
        with open(PT.old2arch(man), encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                rel = r['local_relpath']
                A(rel, 'weights' if rel.endswith('.pt') else 'frozen')

    # ---- 段 3：pkg v8（v105c→v133a）
    for f in ('run_repro_v8.py', 'v133a_stage.py', 'pdlib.py', 'rules_p110.py', 'README_重現步驟_v8.md'):
        A(r'work\repro\pkg_v8' + '\\' + f, 'code')
    G(r'work\repro\pkg_v8\assets_v8\**\*', 'frozen')
    L[:] = [(r, ('weights' if r.startswith(r'work\repro\pkg_v8\assets_v8\weights') else k)) for r, k in L]
    for d in ('EO', 'IR'):   # 凍結 GPU 推論快取（DRILL 文件指定）
        A(r'work\repro\DRILL\v8work\v133a_infer\cache_test\%s.pkl' % d, 'frozen')
    A(r'work\repro\DRILL\交付包清單.md', 'code')

    # ---- 段 4：v134a（QUADREF）
    A(r'work\repro\REPRO9\README_重現步驟_v9.md', 'code')
    for f in ('run_test_gpu.py', 'build_v134a_repro9.py', 'compare_sub.py'):
        A(r'work\repro\REPRO9\v134a_gpu' + '\\' + f, 'code')
    A(r'work\repro\REPRO9\v134a\run_test_cpu.py', 'code')
    for f in ('協定.md', '協定.sha256.txt', r'out\summary.json'):
        A(r'work\repro\REPRO9\v134a_gpu\qwork' + '\\' + f, 'frozen')
    A(r'work\cmd85\R5\QUADREF\quadref.py', 'code')
    for f in ('協定.md', '協定.sha256.txt', r'out\summary.json'):
        A(r'work\cmd85\R5\QUADREF' + '\\' + f, 'frozen')
    A(r'work\cmd85\R5\QUADREF\data\w_FULL\last.pt', 'weights')
    G(r'work\cmd85\R5\GEOBUNDLE\*.py', 'code'); G(r'work\cmd85\R5\GEOBUNDLE\協定*', 'frozen')
    for d in ('p26q', 'rpb22', 'p30pq', 'p44hp'):
        G(r'work\%s\*.py' % d, 'code')
    A(r'work\v75t\pseudo_list.txt', 'frozen')

    # ---- 段 5：v138a（MSFUSE／EOBIG）
    for f in ('cand.py', 'msfuse.py', '第二段協定.md', '第二段協定.sha256.txt'):
        A(r'work\repro\REPRO9\v138a' + '\\' + f, 'code')
    G(r'work\cmd85\R5\EOBIG\*.py', 'code'); G(r'work\cmd85\R5\EOBIG\cand_crack\*.py', 'code')
    for f in ('協定.md', '協定.sha256.txt', r'cand_crack\實作決定.md', r'cand_crack\實作決定.sha256.txt', r'ds\splits.json',
              r'local_full\infer\M_full_s0.pkl', r'local_full\runs\M_full_s0\DONE.json'):
        A(r'work\cmd85\R5\EOBIG' + '\\' + f, 'frozen')
    G(r'work\cmd85\W6\*.py', 'code')
    for s in (0, 1, 2):
        A(r'work\p44hp\a2\data\weights_seed%d\last.pt' % s, 'weights')

    # ---- 比對參考（上傳檔）
    for k, v in U.items():
        if v:
            A(v, 'frozen')
    # 去重（保留第一次）
    seen, out = set(), []
    for r, k in L:
        key = r.lower()
        if key not in seen:
            seen.add(key); out.append((r, k))
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest().upper()


def dest(rel, kind):
    root = {'code': PT.TREE_CODE, 'frozen': PT.TREE_FROZEN, 'weights': PT.TREE_W}[kind]
    return os.path.join(root, rel)


def main():
    items = rules()
    extra = sys.argv[sys.argv.index('--extra') + 1:] if '--extra' in sys.argv else []
    for i in range(0, len(extra), 2):
        items.append((extra[i], extra[i + 1]))
    rows = {'frozen': [], 'weights': [], 'code': []}
    missing = []
    for rel, kind in items:
        src = PT.old2arch(rel)
        if not os.path.isfile(src):
            missing.append(rel); continue
        d = dest(rel, kind)
        s = sha(src)
        if rel in PATCHED and os.path.exists(d):
            rows[kind].append((rel, os.path.relpath(src, PT.ARCHIVE), os.path.getsize(src), s, sha(d), 'patched-copy'))
            continue
        if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(src) and sha(d) == s):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(src, d)
            assert sha(d) == s
        rows[kind].append((rel, os.path.relpath(src, PT.ARCHIVE), os.path.getsize(src), s, s, 'copy'))
    os.makedirs(PT.CHECKSUMS, exist_ok=True)
    for kind, fn in (('frozen', 'frozen_sources_C.csv'), ('weights', 'weights_C.csv'), ('code', 'code_sources_C.csv')):
        with open(os.path.join(PT.CHECKSUMS, fn), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['old_relpath(AI-CUP 根)', 'archive_relpath(AIcup-2026 根)', 'bytes', 'sha256_source', 'sha256_in_package', 'note'])
            for r in sorted(rows[kind]):
                w.writerow(r)
    n = {k: len(v) for k, v in rows.items()}
    mb = {k: round(sum(r[2] for r in v) / 2**20, 1) for k, v in rows.items()}
    print('collected', n, 'MB', mb)
    if missing:
        print('MISSING in archive (%d):' % len(missing)); print('\n'.join(missing))


if __name__ == '__main__':
    main()
