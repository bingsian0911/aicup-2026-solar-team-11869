# -*- coding: utf-8 -*-
r"""成因句評分共用（逐字取自原程式，只改路徑）：
  load_labelme、approx_group ← 05_實驗\colab_runs\payload\qwen\common.py
  category（kfix）           ← 05_實驗\mytools\text_category.py
  load_rows                  ← 05_實驗\fable\e0_h\text_arms\scripts\tscore.py
  refs_kfix                  ← 05_實驗\consult\round31_fable\r31.py
  Batch（快速 BERTScore）     ← 05_實驗\consult\round31_fable\fastbs.py
只讀官方訓練標註的 reason 欄；不讀測試影像。"""
import os, re, csv, json, collections
import numpy as np
import lib  # noqa: F401  （設定 HF_HOME 等離線環境變數）
C = lib.C
import torch  # noqa: E402

CLASSES = ('solar_panel', 'hotspot', 'crack')


def bbox(points):
    xs = [float(p[0]) for p in points]; ys = [float(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def load_labelme(path):
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    objs = []
    for s in d.get('shapes', []):
        if s.get('label') not in CLASSES or len(s.get('points') or []) < 2:
            continue
        objs.append({'label': s['label'], 'points': s['points'], 'box': bbox(s['points']),
                     'reason': (s.get('reason') or '').strip()})
    return d.get('imageWidth'), d.get('imageHeight'), objs


def approx_group(label, reason):
    r = reason or ''
    if label == 'crack':
        if re.search('衝擊|撞擊|外力|外物', r):
            return 'crack/外力撞擊'
        if re.search('導電|電流|電性', r):
            return 'crack/破裂影響導電'
        return 'crack/表層局部破損'
    if re.search('旁路|電池串|整串', r):
        return 'hotspot/旁路二極體或電池串'
    if re.search('模組板|破裂|破損|龜裂|碎裂|裂損', r):
        return 'hotspot/模組板破裂'
    if re.search('隱裂|電性|微裂|接觸|內部', r):
        return 'hotspot/隱裂或電性異常'
    if re.search('裂紋', r):
        return 'hotspot/電池片裂紋'
    return 'hotspot/其他'


FIX = {
    '該片模組的板體破裂，損傷不僅止於表面。': 'crack/破裂影響導電',
    '模組板出現裂損，並非單純表層刮傷。': 'crack/破裂影響導電',
    '研判破裂已影響電池串導通，局部電阻增加而出現異常高溫。': 'hotspot/模組板破裂',
    '可能係模組內部裂損或接觸不良，造成電阻增加並引發異常發熱。': 'hotspot/隱裂或電性異常',
}


def kfix(label, reason):
    r = (reason or '').strip()
    return FIX.get(r) or approx_group(label, r)


def load_rows():
    gmap = {r['frame_id']: r['group'] for r in csv.DictReader(open(os.path.join(C.DATA, 'train_groups.csv'), encoding='utf8'))}
    ann = {}
    for mod in ('EO', 'IR'):
        d = os.path.join(C.DATA, 'train', mod, 'label')
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.json'):
                ann[(mod, fn[:-5])] = load_labelme(os.path.join(d, fn))
    rows = []
    for (mod, stem), (Wd, H, objs) in ann.items():
        po = ann.get(('IR' if mod == 'EO' else 'EO', stem)); pa = 0 if po is None else sum(o['label'] in ('hotspot', 'crack') for o in po[2])
        for i, o in enumerate(objs):
            if o['label'] in ('hotspot', 'crack') and o['reason']:
                rows.append(dict(id='%s/%s#%d' % (mod, stem, i), mod=mod, stem=stem, i=i, label=o['label'], reason=o['reason'],
                                 g=gmap.get(stem, '?'), points=o['points'], paired=pa))
    return rows, ann, gmap


def refs_kfix(rows):
    R = collections.defaultdict(list)
    for r in rows:
        c = kfix(r['label'], r['reason'])
        if r['reason'] not in R[c]:
            R[c].append(r['reason'])
    return dict(R)


def _load():
    import bert_score
    from bert_score.utils import get_model, get_tokenizer
    tok = get_tokenizer('bert-base-chinese', False); model = get_model('bert-base-chinese', 8, False).eval()
    bl = os.path.join(os.path.dirname(bert_score.__file__), 'rescale_baseline', 'zh', 'bert-base-chinese.tsv')
    rowsb = [l.strip().split(',') for l in open(bl, encoding='utf8')][1:]
    return tok, model, float(rowsb[8][3])


class Batch:
    def __init__(self, refs, device=None):
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu'); self.tok, self.model, self.b = _load(); self.model.to(self.dev)
        self.refs = list(refs); self.rh, self.rm = self._enc(self.refs)
        self.rw = self._inner(self.rm)

    def _enc(self, sents):
        ids = [self.tok.encode(s, add_special_tokens=True, max_length=self.tok.model_max_length, truncation=True) for s in sents]
        L = max(map(len, ids)); x = torch.zeros(len(sents), L, dtype=torch.long); m = torch.zeros(len(sents), L, dtype=torch.long)
        for j, t in enumerate(ids):
            x[j, :len(t)] = torch.tensor(t); m[j, :len(t)] = 1
        x = x.to(self.dev); m = m.to(self.dev)
        with torch.no_grad():
            h = self.model(x, attention_mask=m)[0]
        return h / h.norm(dim=-1, keepdim=True), m.bool()

    @staticmethod
    def _inner(m):
        w = m.clone(); w[:, 0] = False; last = m.sum(1) - 1; w[torch.arange(m.shape[0], device=m.device), last] = False
        return w

    def score(self, cands, bs=48):
        out = np.zeros((len(cands), len(self.refs)), dtype=np.float32); order = sorted(range(len(cands)), key=lambda i: len(cands[i]))
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]; ch, cm = self._enc([cands[j] for j in ix]); cw = self._inner(cm)
            with torch.no_grad():
                sim = torch.einsum('bld,rmd->brlm', ch, self.rh)
                p = sim.masked_fill(~self.rm[None, :, None, :], -2).max(3)[0]
                P = (p * cw[:, None, :]).sum(2) / cw.sum(1)[:, None]
                r = sim.masked_fill(~cm[:, None, :, None], -2).max(2)[0]
                Rr = (r * self.rw[None]).sum(2) / self.rw.sum(1)[None]
                F = 2 * P * Rr / (P + Rr); F = (F - self.b) / (1 - self.b)
            out[ix] = F.float().cpu().numpy()
        return out
