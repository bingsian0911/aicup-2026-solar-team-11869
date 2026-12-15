# AI CUP 2026 太陽能板瑕疵檢測與根因分析

TEAM_11869｜最終提交重現程式

系統分別處理可見光（EO）與熱影像（IR），以旋轉框定位模組，再依灰階與偽彩色 IR 的影像特徵判斷熱點。可見光分支定位破裂，部分 IR 候選使用 EO 對位結果。後處理融合模組分類、局部熱點偵測與影像特徵，輸出四點座標、類別和異常框根因文字。根因文字以官方訓練標註衍生的候選文字離線選定，輸出時按預測類別填入。

## 安裝

在 repo 根目錄以 Python 3.12 執行。量測環境為 Windows 11、RTX 3060 12 GB、系統記憶體 32 GB。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

以下指令中的 `python` 指的是上述虛擬環境的 Python。相依版本見 `requirements-lock.txt`。

## 審查資料

將交給主辦方的重現資產放在 repo 根目錄，與 `config.py` 同層。

| 路徑 | 內容 |
| --- | --- |
| `data/` | 官方 EO、IR 訓練與測試影像、場景群、測試清單、評分套件 |
| `weights/` | 偵測器、分類器、角點精修器與文字評分權重 |
| `frozen/` | 凍結的中間預測、特徵與模型分數、外部資料評級、上傳檔供比對 |
| `train_data/` | 交件包內的自製訓練資料及外部資料衍生樣本 |
| `checksums/` | 資產與輸出雜湊 |

官方壓縮檔也可交由 `python tools/prepare_data.py "<官方資料目錄>"` 解開。Windows 前段重建使用主辦方審查包內的完整前段程式。第三方資源、授權條件及原始資料來源見報告第捌章。

## 重現最終提交

| 步驟 | 指令 | 用途 |
| --- | --- | --- |
| 重建前段定位 | `powershell -ExecutionPolicy Bypass -File run_C_raw.ps1` | 使用相同的權重與凍結中間偵測，在 Windows 重建前段幾何與分類 |
| 以訓練完成的權重推論 | `python src/B_infer/run_B_all.py` | 重算測試端模型分數並執行後處理；結果在 `out/A_regen/` |
| 串接前段與權重推論 | `python tools/rebuild_submission.py` | 以上兩步完成後，從重建的前段結果與重算分數產生提交檔 |
| 核對凍結快取 | `python src/A_chain/run_chain.py --mode frozen` | 以交件快取重現最終檔；可用 CPU，約 1–2 分鐘 |

最終 JSON 共 1,392 張影像、64,483 個物件。預期 SHA-256 為 `504261EA0C23BE39F8991818BFC3A50884B65D34F343B6022D1EDF787D5D0C48`。後處理會執行官方格式檢查。輸出檔名與 SHA 比對記錄可在各輸出目錄的 `chain_report.json` 找到。

在上述硬體，重算模型分數與產生提交檔約 56 分鐘，若併計前段鏈的重建約 163 分鐘。前段以凍結偵測輸出為起點。套件中完整的重訓設定見 `src/D_train/cls/COMMANDS.md`。

## 重訓

```powershell
python tools/run_D_queue.py --set short
python tools/run_D_queue.py --set long
```

訓練程式將權重寫到 `out/D_train/`。可用 `tools/swap_weights.py` 將指定的新權重接入既有推論流程，再執行權重推論指令。三個 YOLO 模型在相同硬體重訓後權重張量相同；三個聯合訓練分類器重訓後代入時，有 8 個模組的類別改變。使用交件權重重現競賽所繳的輸出。
