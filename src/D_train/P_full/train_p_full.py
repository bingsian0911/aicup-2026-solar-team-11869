# -*- coding: utf-8 -*-
r"""重訓 P_full（v140a SPLITOV 的第二成員；yolo11s-obb）。
原程式：05_實驗\cmd85\R6\Fable\PVIS\fuse\train_p.py／repro_P_full\train_p_repro.py。改動：只改路徑（資料、預訓練權重、輸出）；
配方逐項不變：yolo11s-obb.pt、imgsz 1280、batch 4、60 輪、patience 30、workers 2、seed 0、deterministic、amp、save_period 5。
資料：train_data\pvisfull（官方 EO_all train 1,046／val 170＋300 個 PVIS 圖塊，共 train 1,346；由原 build_data.py 建立後複製）。
2026-11-28 在同一台 RTX 3060 以 train_p_repro.py 重訓，測試推論 P_full.pkl 與原檔 SHA 相同（REPRO11 盤點第 2 列；實測 4,190 s）。
用法（建議經 GPU 鎖）：
  python tools\gpu_exec.py train_P_full out\D_train\_metrics -- .venv\Scripts\python.exe -u src\D_train\P_full\train_p_full.py
  可加 --epochs N 做冒煙測試（N≠60 時輸出到 runs\P_full_smoke，不寫 DONE）。中斷後重跑同指令自動從 last.pt 續跑。"""
import hashlib, os, sys, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'common'))
import lib  # noqa: E402
C = lib.C

DS = os.path.join(C.PKG, 'train_data', 'pvisfull')
PRETRAIN = os.path.join(C.WEIGHTS, 'feat', 'pretrained', 'yolo11s-obb.pt')
OUTD = os.path.join(C.OUT, 'D_train', 'P_full')
os.environ["WANDB_MODE"] = "disabled"; os.environ["PYTHONUTF8"] = "1"
os.environ["YOLO_CONFIG_DIR"] = os.path.join(OUTD, '_yolo_cfg'); os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
os.environ["YOLO_OFFLINE"] = "true"; os.environ["YOLO_AUTOINSTALL"] = "false"
# [打包修補] Ultralytics 8.4.201 在 YOLO_OFFLINE 下訓練時仍會下載 Arial.ttf（2026-12-11 冒煙測試實際發生一次）；
# 先放入本機副本（weights\feat\pretrained\Arial.ttf，SHA 525979…2BD9，與檔案庫 05_實驗\cmd85\IGNRT\yolo\Ultralytics\Arial.ttf 相同）避免連網。
_FONT_DST = os.path.join(os.environ["YOLO_CONFIG_DIR"], 'Ultralytics', 'Arial.ttf')
if not os.path.exists(_FONT_DST):
    import shutil
    os.makedirs(os.path.dirname(_FONT_DST), exist_ok=True)
    shutil.copyfile(os.path.join(C.WEIGHTS, 'feat', 'pretrained', 'Arial.ttf'), _FONT_DST)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=int, default=60); a = ap.parse_args()
    name = 'P_full' if a.epochs == 60 else 'P_full_smoke'
    RUN = os.path.join(OUTD, 'runs', name)
    LOG = os.path.join(OUTD, 'logs', f'train_{name}.log'); os.makedirs(os.path.dirname(LOG), exist_ok=True)

    def log(*x):
        s = time.strftime("%H:%M:%S ") + " ".join(str(y) for y in x)
        print(s, flush=True)
        open(LOG, "a", encoding="utf-8").write(s + "\n")
    yaml = os.path.join(DS, 'data.yaml')
    open(yaml, 'w', encoding='utf-8').write('path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: crack\n' % DS.replace('\\', '/'))
    import torch, ultralytics
    from ultralytics import YOLO
    assert ultralytics.__version__ == "8.4.201", ultralytics.__version__
    if os.path.exists(os.path.join(RUN, "DONE.txt")):
        log("已完成"); return
    t0 = time.time()

    def on_end(tr):
        log("第 %d／%d 輪完成 累計 %.1f 分 峰值顯存 %d MiB" % (tr.epoch + 1, a.epochs, (time.time() - t0) / 60, torch.cuda.max_memory_reserved() / 2 ** 20))
    last = os.path.join(RUN, "weights", "last.pt")
    try:
        if os.path.exists(last):
            log("從 last.pt 續跑"); m = YOLO(last); m.add_callback("on_train_epoch_end", on_end); m.train(resume=True)
        else:
            log("開始訓練 epochs %d；GPU %s" % (a.epochs, torch.cuda.get_device_name(0)))
            m = YOLO(PRETRAIN); m.add_callback("on_train_epoch_end", on_end)
            m.train(data=yaml, epochs=a.epochs, imgsz=1280, batch=4, workers=2, device=0,
                    project=os.path.join(OUTD, 'runs'), name=name, exist_ok=True, patience=30, seed=0, deterministic=True, amp=True,
                    plots=False, save_period=5)
    except torch.cuda.OutOfMemoryError as e:
        log("OOM，停止（不改 batch）：", str(e)[:300]); sys.exit(3)
    best, last = os.path.join(RUN, "weights", "best.pt"), os.path.join(RUN, "weights", "last.pt")
    if a.epochs == 60 and os.path.exists(best) and os.path.exists(last):
        open(os.path.join(RUN, "DONE.txt"), 'w', encoding='utf-8').write("完成 %s\nbest %s\nlast %s\n" % (time.strftime("%F %T"), lib.sha256(best), lib.sha256(last)))
        log("完成；best", lib.sha256(best), "（原 P_full best＝ECEB005336292CCBDE69633920DBBC40F86F84D4822890E7609A84A17B532335）")


if __name__ == "__main__":
    main()
