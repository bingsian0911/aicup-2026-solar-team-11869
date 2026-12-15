# -*- coding: utf-8 -*-
"""P26-Q：四角點精修（含預測 IoU 增量閘門），EO＋IR，只改 solar_panel 座標。

子命令：build（訓練 ROI）／train／evaluate。規格見 protocol.md（寫定後不改）。
只讀訓練集影像與標註，不讀測試影像。訓練提案為「GT 外接矩形＋固定抖動」，
留出評估用各域既有偵測器的離線（OOF，out-of-fold，沒看過該場景）預測。
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "mytools")))
DATA = os.path.abspath(os.path.join(HERE, "..", "baseline", "aicup_pv_baseline", "data"))

# ---------------- 協定常數（protocol.md 第二節；寫定後不改） ----------------
ROI, EXPAND = 128, 1.3
OFFS = 10.0                      # 模型輸出 = 實際值 × OFFS（只是放大訊號）
FALLBACK_FRAC = 0.20             # 任一角點偏移 > 0.20 × 短邊 → 退回原框
GATE_TAU = 0.0                   # 預測 IoU 增量 <= 0 → 退回
TRAIN_SCENES = ["G01", "G02", "G03", "G04", "G05", "G09"]
HOLD_IR_SMALL = ["G06", "G08", "G12"]
HOLD_LARGE = ["G07", "G10", "G11"]  # IR 大模組與 EO 共用
HOLD_ALL = sorted(HOLD_IR_SMALL + HOLD_LARGE)
EO_SCALES = [1.0, 0.35, 0.22]
CAP_BOXES_PER_CELL = 3000        # 每個（域,場景）最多取樣的 GT 框數
K_DRAWS = 3                      # 每框抖動次數
JIT_BIAS = (-0.02, 0.04)         # 整體尺度偏差（相對該軸長度，U 分佈）
JIT_EDGE_SIGMA = 0.03            # 每條邊獨立位移（相對該軸長度）
JIT_ROT_DEG = 1.0
LABEL = "solar_panel"


# ---------------- 幾何工具 ----------------
def frame_of(pts):
    P = np.asarray(pts, dtype=np.float64)
    c = P.mean(0)
    e1, e2 = P[1] - P[0], P[2] - P[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    u, Lu, Lv = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
    u = u / max(np.linalg.norm(u), 1e-9)
    if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
        u = -u
    v = np.array([-u[1], u[0]])
    return c, u, v, Lu, Lv


def canon_corners(c, u, v, Lu, Lv):
    return np.array([c - Lu / 2 * u - Lv / 2 * v, c + Lu / 2 * u - Lv / 2 * v,
                     c + Lu / 2 * u + Lv / 2 * v, c - Lu / 2 * u + Lv / 2 * v])


def crop_roi(img_bgr, fr):
    c, u, v, Lu, Lv = fr
    a = EXPAND * Lu / ROI * u
    b = EXPAND * Lv / ROI * v
    o = c - EXPAND * Lu / 2 * u - EXPAND * Lv / 2 * v
    M = np.array([[a[0], b[0], o[0]], [a[1], b[1], o[1]]], dtype=np.float64)
    roi = cv2.warpAffine(img_bgr, M, (ROI, ROI), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return roi[:, :, ::-1].copy()


def align_gt(prop4, gt4):
    G = np.asarray(gt4, dtype=np.float64)
    best, bd = None, 1e30
    for rev in (False, True):
        Q = G[::-1] if rev else G
        for s in range(4):
            R = np.roll(Q, s, axis=0)
            d = ((R - prop4) ** 2).sum()
            if d < bd:
                bd, best = d, R
    return best


def quad_iou(A, B):
    """向量化四邊形 IoU。A,B: (n,4,2)。自相交者用 make_valid 修。"""
    pa = shapely.make_valid(shapely.polygons(A))
    pb = shapely.make_valid(shapely.polygons(B))
    inter = shapely.area(shapely.intersection(pa, pb))
    uni = shapely.area(pa) + shapely.area(pb) - inter
    return np.where(uni > 0, inter / np.maximum(uni, 1e-12), 0.0)


def is_convex_simple(P):
    cr = []
    for i in range(4):
        a, b, c = P[i], P[(i + 1) % 4], P[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    cr = np.array(cr)
    return bool(np.all(cr > 0) or np.all(cr < 0))


def jitter_rect(gt4, rng):
    """GT 四邊形 → 最小外接矩形 → 固定抖動（整體尺度偏差＋逐邊位移＋小旋轉）。回傳 4 點矩形。"""
    rect = cv2.boxPoints(cv2.minAreaRect(np.asarray(gt4, dtype=np.float32))).astype(np.float64)
    c, u, v, Lu, Lv = frame_of(rect)
    b = rng.uniform(*JIT_BIAS)
    s = rng.normal(0, JIT_EDGE_SIGMA, 4) + b / 2          # 左右上下四條邊向外位移
    x0, x1 = -Lu / 2 - s[0] * Lu, Lu / 2 + s[1] * Lu
    y0, y1 = -Lv / 2 - s[2] * Lv, Lv / 2 + s[3] * Lv
    if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
        return rect
    th = np.deg2rad(rng.normal(0, JIT_ROT_DEG))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    loc = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ R.T
    return c + loc[:, :1] * u + loc[:, 1:2] * v


def scale_image(img, f):
    H, W = img.shape[:2]
    if f == 1.0:
        return img, 1.0, 1.0, 0, 0
    w, h = max(1, int(round(W * f))), max(1, int(round(H * f)))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros_like(img)
    ox, oy = (W - w) // 2, (H - h) // 2
    canvas[oy:oy + h, ox:ox + w] = small
    return canvas, w / W, h / H, ox, oy


def read_groups():
    with open(os.path.join(DATA, "train_groups.csv"), encoding="utf-8") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def img_path(dom, fid):
    return os.path.join(DATA, "train", dom, "image", fid + ".jpg")


# ---------------- build ----------------
def cmd_build(a):
    from tiou_score import load_gt
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    groups = read_groups()
    gt = load_gt(os.path.join(DATA, "train"))
    rng = np.random.RandomState(a.seed)
    plan = []  # (dom, fid, scene, box_idx, scale, k)
    for dom in ("EO", "IR"):
        for sc in TRAIN_SCENES:
            fids = sorted(f for f, g in groups.items() if g == sc)
            if a.limit:
                fids = fids[:a.limit]
            boxes = [(f, i) for f in fids for i, o in enumerate(gt["train/%s/image/%s.jpg" % (dom, f)])
                     if o["label"] == LABEL and len(o["points"]) == 4]
            p = min(1.0, CAP_BOXES_PER_CELL / max(1, len(boxes)))
            for f, i in boxes:
                if rng.rand() > p:
                    continue
                for k in range(K_DRAWS):
                    sc_f = EO_SCALES[rng.randint(len(EO_SCALES))] if dom == "EO" else 1.0
                    plan.append((dom, f, sc, i, sc_f, k))
    # 訓練場景與留出場景不得相交
    assert not {p[2] for p in plan} & set(HOLD_ALL)
    plan.sort(key=lambda t: (t[0], t[1], t[4]))
    N = len(plan)
    print("planned ROIs", N, flush=True)
    rois = np.lib.format.open_memmap(os.path.join(out, "rois.npy"), mode="w+", dtype=np.uint8, shape=(N, ROI, ROI, 3))
    rows = []
    cur, canv = None, None
    t0 = time.time()
    for n, (dom, f, sc, i, sf, k) in enumerate(plan):
        if (dom, f, sf) != cur:
            img = cv2.imread(img_path(dom, f))
            canv = scale_image(img, sf)
            cur = (dom, f, sf)
        canvas, fx, fy, ox, oy = canv
        g = np.array(gt["train/%s/image/%s.jpg" % (dom, f)][i]["points"], dtype=np.float64)
        g = g * np.array([fx, fy]) + np.array([ox, oy])
        prop = jitter_rect(g, rng)
        fr = frame_of(prop)
        pc = canon_corners(*fr)
        tgt = align_gt(pc, g)
        short = min(fr[3], fr[4])
        dloc = np.stack([(tgt - pc) @ fr[1], (tgt - pc) @ fr[2]], 1) / short
        rois[n] = crop_roi(canvas, fr)
        iou0 = float(quad_iou(pc[None], tgt[None])[0])
        rows.append([n, dom, f, sc, sf, fr[3] / short, short, iou0] + dloc.reshape(-1).tolist())
        if n % 2000 == 0:
            print("build %d/%d %.0fs" % (n, N, time.time() - t0), flush=True)
    rois.flush()
    with open(os.path.join(out, "meta.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "dom", "fid", "scene", "scale", "ratio", "short", "iou0"] + ["d%d" % j for j in range(8)])
        w.writerows(rows)
    man = {"n_rois": N, "seed": a.seed, "limit": a.limit, "train_scenes": TRAIN_SCENES, "holdout": HOLD_ALL,
           "jitter": {"bias": JIT_BIAS, "edge_sigma": JIT_EDGE_SIGMA, "rot_deg": JIT_ROT_DEG},
           "cap_boxes_per_cell": CAP_BOXES_PER_CELL, "k_draws": K_DRAWS, "eo_scales": EO_SCALES,
           "train_groups_sha256": sha256(os.path.join(DATA, "train_groups.csv"))}
    json.dump(man, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("build 完成 %.1f 分" % ((time.time() - t0) / 60), flush=True)


# ---------------- 模型 ----------------
def build_model(pretrained=True):
    import torch
    import torchvision
    m = torchvision.models.resnet18(weights=None)
    if pretrained:
        p = os.path.join(torch.hub.get_dir(), "checkpoints", "resnet18-f37072fd.pth")  # [可攜] 原為 ~\.cache\torch\hub\...
        m.load_state_dict(torch.load(p, map_location="cpu"))
    m.fc = torch.nn.Linear(512, 9)   # 8 個角點偏移＋1 個預測 IoU 增量
    torch.nn.init.zeros_(m.fc.weight)
    torch.nn.init.zeros_(m.fc.bias)
    return m


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def to_tensor(rois_u8, dev):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(rois_u8)).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return (x - torch.from_numpy(MEAN).to(dev)) / torch.from_numpy(STD).to(dev)


def canon_norm(ratio):
    """正規化座標（短邊=1）下的標準矩形角點，shape (n,4,2)。"""
    r = np.asarray(ratio, dtype=np.float64)
    z = np.zeros_like(r)
    return np.stack([np.stack([-r / 2, z - .5], 1), np.stack([r / 2, z - .5], 1),
                     np.stack([r / 2, z + .5], 1), np.stack([-r / 2, z + .5], 1)], 1)


# ---------------- train ----------------
def cmd_train(a):
    import torch
    work = os.path.abspath(a.work)
    t0 = time.time()
    rois = np.load(os.path.join(work, "rois.npy"), mmap_mode="r")
    meta = list(csv.reader(open(os.path.join(work, "meta.csv"), encoding="utf-8")))[1:]
    ratio = np.array([float(r[5]) for r in meta])
    tgt = np.array([[float(x) for x in r[8:16]] for r in meta], dtype=np.float32)
    cell = np.array([r[1] + r[3] for r in meta])
    N = len(meta)
    uniq, cnt = np.unique(cell, return_counts=True)
    w = np.array([dict(zip(uniq, 1.0 / cnt))[c] for c in cell])
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    dev = torch.device("cpu" if str(a.device) == "cpu" else "cuda:%s" % a.device)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    lossf = torch.nn.SmoothL1Loss()
    ckdir = os.path.join(work, "weights_seed%d" % a.seed)
    os.makedirs(ckdir, exist_ok=True)
    ck = os.path.join(ckdir, "ckpt.pt")
    start = 0
    logp = os.path.join(ckdir, "train.csv")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start = s["epoch"]; rng.set_state(s["rng"])
        print("續跑自 epoch", start, flush=True)
    else:
        with open(logp, "w", newline="") as fh:
            csv.writer(fh).writerow(["epoch", "loss_off", "loss_gain", "seconds"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print("N=%d cells=%s device=%s" % (N, dict(zip(uniq, cnt)), dev), flush=True)
    for ep in range(start, a.epochs):
        te = time.time()
        model.train()
        idx = rng.choice(N, size=min(N, a.samples_per_epoch) if a.samples_per_epoch else N, replace=True, p=w / w.sum())
        idx = np.sort(idx)  # 排序以利 memmap 讀取
        perm = rng.permutation(len(idx)); idx = idx[perm]
        lo = lg = 0.0; nb = 0
        for i in range(0, len(idx), a.batch):
            b = np.sort(idx[i:i + a.batch])
            x = to_tensor(rois[b], dev)
            y = torch.from_numpy(tgt[b]).to(dev)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                out = model(x)
            out = out.float()
            pred_off = out[:, :8]
            l_off = lossf(pred_off, y * OFFS)
            # 預測 IoU 增量：以（偵測後）預測角點對 GT 的 IoU 減去提案對 GT 的 IoU
            with torch.no_grad():
                pc = canon_norm(ratio[b])
                gtq = pc + tgt[b].reshape(-1, 4, 2)
                prq = pc + (pred_off.detach().cpu().numpy() / OFFS).reshape(-1, 4, 2)
                d_true = quad_iou(prq, gtq) - quad_iou(pc, gtq)
            l_gain = lossf(out[:, 8], torch.from_numpy(d_true * OFFS).float().to(dev))
            loss = l_off + l_gain
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            lo += l_off.item() * len(b); lg += l_gain.item() * len(b); nb += len(b)
        sched.step()
        with open(logp, "a", newline="") as fh:
            csv.writer(fh).writerow([ep + 1, lo / nb, lg / nb, time.time() - te])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "rng": rng.get_state()}, ck)
        print("epoch %d off %.5f gain %.5f %.0fs" % (ep + 1, lo / nb, lg / nb, time.time() - te), flush=True)
    torch.save(model.state_dict(), os.path.join(ckdir, "last.pt"))
    print("train 完成 %.1f 分" % ((time.time() - t0) / 60), flush=True)


# ---------------- evaluate ----------------
def refine(model, canvas, objs, dev, mode):
    """mode: 'all'（不閘門）或 'gated'。回傳 (objs', 統計)。框數／順序／label／conf 不變。"""
    import torch
    out = [dict(o) for o in objs]
    idx = [i for i, o in enumerate(objs) if o["label"] == LABEL and len(o["points"]) == 4]
    st = {"n": len(idx), "fb_offset": 0, "fb_convex": 0, "gate_off": 0, "gain": []}
    if not idx:
        return out, st
    frs = [frame_of(objs[i]["points"]) for i in idx]
    rois = np.stack([crop_roi(canvas, fr) for fr in frs])
    with torch.no_grad():
        res = np.concatenate([model(to_tensor(rois[i:i + 64], dev)).float().cpu().numpy() for i in range(0, len(rois), 64)])
    for i, fr, r in zip(idx, frs, res):
        c, u, v, Lu, Lv = fr
        short = min(Lu, Lv)
        d = r[:8].reshape(4, 2) / OFFS
        gain = r[8] / OFFS
        st["gain"].append(float(gain))
        off = (d[:, :1] * u[None] + d[:, 1:2] * v[None]) * short
        new = canon_corners(*fr) + off
        if np.any(np.linalg.norm(d, axis=1) > FALLBACK_FRAC):
            st["fb_offset"] += 1
            continue
        if not is_convex_simple(new):
            st["fb_convex"] += 1
            continue
        if mode == "gated" and gain <= GATE_TAU:
            st["gate_off"] += 1
            continue
        out[i]["points"] = new.tolist()
    return out, st


def load_holdout(limit):
    """回傳 cells: {cell_name: (stratum, scene, scale, dom, [(key, fid, base_objs)])}"""
    groups = read_groups()
    cells = {}
    fp_ir = pickle.load(open(os.path.join(HERE, "..", "fable", "data", "fit_preds_IR.pkl"), "rb"))
    for (m, fid), polys in sorted(fp_ir.items()):
        sc = groups[fid]
        st = "IR_small" if sc in HOLD_IR_SMALL else "IR_large"
        name = "IR|%s" % sc
        cells.setdefault(name, (st, sc, 1.0, "IR", []))[4].append(
            ("train/IR/image/%s.jpg" % fid, fid, [{"label": LABEL, "points": p, "conf": 1.0} for p in polys]))
    for f in EO_SCALES:
        pk = os.path.join(HERE, "..", "codex_panel21", "baseline", "pred_f%s.pkl" % f)
        base = pickle.load(open(pk, "rb"))
        for key, objs in sorted(base.items()):
            fid = os.path.splitext(os.path.basename(key))[0]
            sc = groups[fid]
            cells.setdefault("EO|%s|f%s" % (sc, f), ("EO_f%s" % f, sc, f, "EO", []))[4].append(
                (key, fid, [o for o in objs if o["label"] == LABEL]))
    if limit:
        for k in cells:
            cells[k][4][:] = cells[k][4][:limit]
    return cells


def cmd_evaluate(a):
    import torch
    from tiou_score import load_gt, score
    torch.set_num_threads(a.threads)
    work = os.path.abspath(a.work)
    gt_full = load_gt(os.path.join(DATA, "train"))
    dev = torch.device("cpu" if str(a.device) == "cpu" else "cuda:%s" % a.device)
    cells = load_holdout(a.limit)
    tw = json.load(open(os.path.join(HERE, "test_weights.json"), encoding="utf-8"))
    sw = tw["stratum_weights"]
    eo_small = tw["panel_by_dom_band"]["EO|small<60"]
    eo_tot = eo_small + tw["panel_by_dom_band"]["EO|large>=60"]
    W = {"IR_small": sw["IR_small"], "IR_large": sw["IR_large"], "EO_f1.0": sw["EO"] * (1 - eo_small / eo_tot),
         "EO_f0.35": sw["EO"] * eo_small / eo_tot / 2, "EO_f0.22": sw["EO"] * eo_small / eo_tot / 2}
    per_seed = {}
    for wp in a.weights:
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(wp, map_location="cpu"))
        model.to(dev).eval()
        rows = []
        for name, (st, sc, f, dom, items) in sorted(cells.items()):
            gt, base, ref = {}, {}, {"all": {}, "gated": {}}
            stats = {"all": [], "gated": []}
            for key, fid, objs in items:
                img = cv2.imread(img_path(dom, fid))
                canvas, fx, fy, ox, oy = scale_image(img, f)
                gt[key] = [{"label": o["label"], "points": [[p[0] * fx + ox, p[1] * fy + oy] for p in o["points"]]}
                           for o in gt_full[key] if o["label"] == LABEL]
                base[key] = objs
                for mode in ("all", "gated"):
                    ref[mode][key], s_ = refine(model, canvas, objs, dev, mode)
                    stats[mode].append(s_)
                    assert len(ref[mode][key]) == len(objs) and all(
                        r["label"] == b["label"] and r["conf"] == b["conf"] for r, b in zip(ref[mode][key], objs))
            ks = list(base)
            A = score(gt, base, ks, classes=(LABEL,))["F1_" + LABEL]
            row = {"cell": name, "stratum": st, "scene": sc, "scale": f, "images": len(ks), "A_TIoU": A}
            for mode in ("all", "gated"):
                B = score(gt, ref[mode], ks, classes=(LABEL,))["F1_" + LABEL]
                n = sum(s_["n"] for s_ in stats[mode])
                row["B_%s" % mode] = B
                row["d_%s" % mode] = B - A
                row["fb_%s" % mode] = (sum(s_["fb_offset"] + s_["fb_convex"] for s_ in stats[mode]) / n) if n else 0.0
            n = sum(s_["n"] for s_ in stats["gated"])
            row["gate_off_rate"] = sum(s_["gate_off"] for s_ in stats["gated"]) / n if n else 0.0
            rows.append(row)
            print(wp, name, "A %.4f all %+.4f gated %+.4f gate_off %.2f" % (A, row["d_all"], row["d_gated"], row["gate_off_rate"]), flush=True)
        per_seed[wp] = rows
    # 聚合：以各 seed 逐格 Δ 取平均；加權 ΔW（層內場景等權）
    names = [r["cell"] for r in next(iter(per_seed.values()))]
    mean_d = {}
    for mode in ("all", "gated"):
        mean_d[mode] = {n: float(np.mean([[r["d_" + mode] for r in rows if r["cell"] == n][0] for rows in per_seed.values()])) for n in names}
    strat = {}
    for mode in ("all", "gated"):
        sd = {}
        for r in next(iter(per_seed.values())):
            sd.setdefault(r["stratum"], []).append(mean_d[mode][r["cell"]])
        strat[mode] = {s: float(np.mean(v)) for s, v in sd.items()}
    dec = {"weights_used": W, "n_seeds": len(per_seed), "limit": a.limit}
    for mode in ("all", "gated"):
        dW = sum(W[s] * strat[mode].get(s, 0.0) for s in W)
        worst = min(mean_d[mode].items(), key=lambda kv: kv[1])
        dec[mode] = {"stratum_dTIoU": strat[mode], "dW_weighted_panel": dW, "dTotal_x0.25": dW * 0.25,
                     "worst_cell": worst[0], "worst_dTIoU": worst[1],
                     "J1_dW>=+0.010": bool(dW >= 0.010), "J2_all_cells>=-0.006": bool(worst[1] >= -0.006),
                     "J3_count_class_unchanged": True}
    g = dec["gated"]
    dec["per_seed_dW_gated"] = {}
    for wp, rows in per_seed.items():
        sd = {}
        for r in rows:
            sd.setdefault(r["stratum"], []).append(r["d_gated"])
        dec["per_seed_dW_gated"][os.path.basename(os.path.dirname(wp))] = float(sum(W[s] * np.mean(v) for s, v in sd.items()))
    # 種子一致性：seed0（套用用的主模型）須 >= +0.010，其餘種子各須 >= +0.005
    ps = dec["per_seed_dW_gated"]
    seed_ok = all((v >= 0.010 if k.endswith("seed0") else v >= 0.005) for k, v in ps.items())
    dec["J4_seed_consistency(seed0>=+0.010, others>=+0.005)"] = bool(seed_ok)
    dec["VERDICT_primary(gated)"] = "PASS" if (g["J1_dW>=+0.010"] and g["J2_all_cells>=-0.006"] and seed_ok) else "FAIL（關閉本配方，不改閘門重試）"
    dec["hotspot_crack"] = "本輪不精修；留出場景無 hotspot、crack 只 8 框且無 OOF 提案，分開報告為 n/a（見 protocol 第七節）"
    tag = a.tag
    with open(os.path.join(work, "metrics_%s.csv" % tag), "w", newline="", encoding="utf-8") as fh:
        allrows = [dict(seed=os.path.basename(os.path.dirname(wp)), **r) for wp, rows in per_seed.items() for r in rows]
        w_ = csv.DictWriter(fh, fieldnames=list(allrows[0])); w_.writeheader(); w_.writerows(allrows)
    json.dump(dec, open(os.path.join(work, "decision_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dec, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=2026); b.add_argument("--limit", type=int, default=0)
    t = sp.add_parser("train"); t.add_argument("--work", required=True)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--batch", type=int, default=128)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--device", default="0")
    t.add_argument("--threads", type=int, default=2); t.add_argument("--samples-per-epoch", dest="samples_per_epoch", type=int, default=0)
    e = sp.add_parser("evaluate"); e.add_argument("--work", required=True)
    e.add_argument("--weights", nargs="+", required=True); e.add_argument("--device", default="0")
    e.add_argument("--threads", type=int, default=2); e.add_argument("--limit", type=int, default=0)
    e.add_argument("--tag", default="eval")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
