# -*- coding: utf-8 -*-
r"""v138a → v139a：hotspot 成因句第三子句「伴隨局部電阻上升」→「伴隨電阻上升」。
封存內沒有 v139a 的建檔程式；本檔依 02_上傳紀錄\版本紀錄.md 的 v139a 節與 05_實驗\cmd85\R6\R12\TEXTMAX\結果.md 第四節
「建版步驟」逐字實作：對 label=="hotspot" 的每個物件換句；crack、solar_panel、座標、順序、label 不動（逐物件斷言）。
輸出格式＝json.dump(ensure_ascii=False) 預設分隔符（版本紀錄：v139a 比 v138a 大是 JSON 空白格式不同）。
用法：python text_v139a.py <v138a.json> <out.json>"""
import json, sys

OLD, NEW = '伴隨局部電阻上升', '伴隨電阻上升'


def main(src, dst):
    sub = json.load(open(src, encoding='utf-8'))
    ref = json.load(open(src, encoding='utf-8'))
    n = 0
    for k, objs in sub.items():
        for o in objs:
            if o['label'] == 'hotspot':
                r = o['reason']
                assert r.count(OLD) == 1, (k, r)
                o['reason'] = r.replace(OLD, NEW); n += 1
    for k in ref:   # 斷言：只有 hotspot 的 reason 改變
        assert len(ref[k]) == len(sub[k])
        for a, b in zip(ref[k], sub[k]):
            assert a['label'] == b['label'] and a['points'] == b['points'] and list(a) == list(b)
            if a['label'] != 'hotspot':
                assert a == b
    with open(dst, 'w', encoding='utf-8') as f:
        json.dump(sub, f, ensure_ascii=False)
    print('hotspot 換句', n, '→', dst)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
