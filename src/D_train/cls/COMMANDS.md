# D：模組分類器群重訓指令（RTX 3060 12 GB；在套件根目錄執行）

```powershell
$env:PYTHONUTF8='1'; $py='.\.venv\Scripts\python.exe'; $m='out\D_train\_metrics'
```

所有指令都經 `tools\gpu_exec.py` 取 GPU 鎖並記錄時間與 NVML 顯存峰值。輸出在 `out\D_train\<族>\<tag>\final.pt`（格式與原 checkpoint 相同：`net`、`ema`、`arch`、`arm`、`cfg`）。
重訓不會逐位元重現原權重：原 R21 程式沒有 `torch.manual_seed`（Dropout 未固定種子），而且所有族都在 GPU 上用 bf16/fp16 做反向傳播（cuDNN 反向核心不保證決定性）。

## 1. R21 三隻（約 1 小時；建議）
起點 `weights\cls\vlm3_<arch>_G_s0.pt`（EMA），官方 G01–G04 灰階 IR＋`frozen\vlm_labels\train_meta_official_v3_vlm.pkl` 外部資料，4 epochs、lr 4e-5、seed 2026、批次 4、bf16。
每隻訓練完直接推論測試偽彩色 [B] 通道，輸出 `out\D_train\r21\cache\r21_<arch>_G_test_pseudo_B_p.npy`（與凍結快取同名）。
```powershell
& $py tools\gpu_exec.py d_r21 $m -- $py -u src\D_train\cls\train_r21.py effnetv2_m swin_small convnext_small
```
原時間（由 05_實驗\cmd85\R21_OFFICIAL_JOINT\runs 檔案時間推得）：訓練 effnetv2_m ≤7.1 分、swin_small 6.5 分、convnext_small 5.8 分；原程式每隻另做 T/G 偽彩色＋灰階推論約 7–9 分（這裡只做 [B]，3060 上 130–210 秒/隻）。
`--logo4` 會先跑原 Phase 1（LOGO-4 驗證，4 隻 effnetv2_m，各 3 epochs；只產生驗證數字，不進提交）。

## 2. 長時間訓練（只列指令；未實跑）
`src\D_train\cls\train_long.py`，超參數逐字照原程式。

| 族 | 指令 | 原程式／原設定 | 原耗時 |
|---|---|---|---|
| W5 ×4 | `& $py tools\gpu_exec.py d_w5 $m -- $py -u src\D_train\cls\train_long.py w5 G:0 G:1 T:0 T:1` | `05_實驗\cmd85\W5\s2_train.py`：ResNet18（torchvision ImageNet 起點）、14 epochs、8 張/批、AdamW 3e-4、fp16＋GradScaler、channels_last | 原 train_log：約 225–232 秒/epoch ×14 ≈ 53 分/隻（log 未記 GPU；依交辦說明為 Colab T4） |
| R13 effnetv2_m、convnext_small ×4 | `& $py tools\gpu_exec.py d_r13 $m -- $py -u src\D_train\cls\train_long.py r13 effnetv2_m:G effnetv2_m:T convnext_small:G convnext_small:T` | `05_實驗\cmd85\R13_W5NEXT\train_r13_local.py`：10 epochs、批次 4、bf16、PER_EPOCH india 646／pvo 750／pvd 750 | 原本機 3060：effnetv2_m 約 31 分/隻、convnext_small 約 23–25 分/隻 |
| R13 swin_small ×2 | `& $py tools\gpu_exec.py d_r13s $m -- $py -u src\D_train\cls\train_long.py r13 swin_small:G swin_small:T` | `05_實驗\cmd85\R13_W5NEXT\code\train_r13.py`（Colab）：18 epochs、Tesla T4 → 批次 3、fp16＋GradScaler、PER_EPOCH 1292/1300/1300（swin_small 一律用此設定） | 原 Colab T4：約 2 小時 24 分/隻 |
| VLM3 ×6 | `& $py tools\gpu_exec.py d_vlm3 $m -- $py -u src\D_train\cls\train_long.py vlm3 swin_small:G swin_small:T convnext_small:G convnext_small:T effnetv2_m:G effnetv2_m:T` | `05_實驗\cmd85\R20_OFFICIAL_RELABEL\train_r20_vlm.py` run_ft：起點 R13 EMA、6 epochs、lr swin 5e-5／其他 6e-5、POSW 3.5、EMA 0.992、批次 4、bf16 | 原本機 3060：約 16–18 分/隻 |

VLM3 預設起點是封存的 R13 權重 `weights\cls\r13_*`；若要接在重訓的 R13 後面，加 `--init-dir out\D_train\r13`。R21 起點固定為 `weights\cls\vlm3_*`（要用重訓的 VLM3，請把 `out\D_train\vlm3\<tag>\final.pt` 複製過去，或改 `paths.vlm3`）。
長訓練的測試快取：用 `src\B_infer\cls\clslib.py` 同一推論函式（`load_model`＋`infer_image_4tta`／W5 見 `run_all.run_w5`），把 `paths.py` 的權重路徑換成新 `final.pt` 即可。

## 3. 訓練資料（已在套件內）
- `train_data\w5_img\{G,T}\*.png`：外部訓練影像 7,716 張 ×2 臂（G 1,130,450,573 B、T 920,615,852 B）；原 `05_實驗\cmd85\W5\cache\img\`，由 `05_實驗\cmd85\W5\s1_build.py` 從外部資料集建出。逐檔 SHA：`checksums\train_data_w5_img.csv`。
- `train_data\w5_train_meta.pkl`：W5／R13 標註（原 `W5\cache\train_meta.pkl`）。
- `frozen\vlm_labels\train_meta_official_v3_vlm.pkl`：VLM3／R21 標註（Gemini 代理目視評級，不可重生；見該資料夾 README）。
- 官方 G01–G04 灰階 IR：`data\train\IR\{image,label}` 與 `data\train_groups.csv`。
- 預訓練起點（只有 R13 基礎與 W5 需要）：`weights\hf\hub\models--timm--*`、`weights\torch_home\hub\checkpoints\resnet18-f37072fd.pth`。
