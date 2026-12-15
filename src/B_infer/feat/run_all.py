# -*- coding: utf-8 -*-
r"""B（feat 組）一鍵：依序重生 5 個快取並與凍結版比對，量測寫 out\B_regen_cache\_metrics\feat_*.json 與 feat_summary.json。
  1 official_phys_cache.npz        （CPU，12 緒）
  2 test_pseudo_rgb_feats.npz      （CPU）
  3 offT_rgb42_trees_test_pseudo.npz（CPU：offT 渲染 → 42 維特徵 → HGB5／RF／ET 重訓）
  4 官方物理 LR 決定性核對          （CPU）
  5 Ptest.pkl                      （GPU：P_full 推論；CPU：A2 精修）
用法：python src\B_infer\feat\run_all.py [--skip 5]"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import lib  # noqa: E402
import compare_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--skip', nargs='*', default=[]); a = ap.parse_args()
    import s1_official_phys as S1, s2_rgb_forensics as S2, s3_offT_rgb42_hgb5 as S3, s4_lr_determinism as S4, s5_pfull_ptest as S5
    steps = [('1', 'official_phys_cache.npz', S1.run), ('2', 'test_pseudo_rgb_feats.npz', S2.run),
             ('3', 'offT_rgb42_trees_test_pseudo.npz', S3.run), ('4', None, S4.run), ('5', 'Ptest.pkl', S5.run)]
    summ = {}; T0 = time.time()
    md = os.path.join(paths.REGEN, '_metrics'); os.makedirs(md, exist_ok=True)
    for sid, fn, f in steps:
        if sid in a.skip:
            continue
        t = time.time(); m = f(); sec = time.time() - t
        rec = dict(metrics=m, wall_seconds=round(sec, 1))
        if fn:
            rec['compare'] = compare_cache.compare(os.path.join(paths.REGEN, fn), os.path.join(lib.C.F_CACHE, fn))
            print(f'== {fn}: sha_equal={rec["compare"]["sha_equal"]} n_diff={rec["compare"]["n_diff"]}/{rec["compare"]["n_values"]} max_abs={rec["compare"]["max_abs_diff"]}', flush=True)
        if sid == '3':
            rec['compare_features'] = compare_cache.compare(S3.FEAT_OUT, paths.OFFT42_REF)
        if sid == '5':
            rec['compare_raw'] = compare_cache.compare(S5.RAW, paths.PFULL_RAW_REF)
        summ[fn or 'official_lr'] = rec
        json.dump(rec, open(os.path.join(md, f'feat_{sid}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    summ['total_seconds'] = round(time.time() - T0, 1)
    json.dump(summ, open(os.path.join(md, 'feat_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print('total', summ['total_seconds'], 's')


if __name__ == '__main__':
    main()
