# C_raw：從原始資料（官方測試影像＋凍結中間輸入＋權重）沿既有文件化重現鏈重建 v139a。
# 用法（在套件根目錄）：
#   .\run_C_raw.ps1                       # 全部：s0 → s1 → s2 → s3 → s4 → s5（chain 與 doc 兩種）→ s6
#   .\run_C_raw.ps1 -Stages s3,s4         # 只跑部分段（上游輸出需已在 out\C_raw\）
#   .\run_C_raw.ps1 -Collect              # 先從封存（..\..\）重新收集程式／凍結輸入／權重並寫 checksums（套件已含，平常不需要）
# 結果：out\C_raw\v139a.json；各段等級表 out\C_raw\stages.json；log 在 logs\C_raw\；說明 logs\C_raw_notes.md。
# GPU 段（s1、s4）經 tools\gpu_exec.py 取得 GPU 檔案鎖後才執行。
param([string]$Stages = 's0,s1,s2,s3,s4,s5,s6', [switch]$Collect)
$ErrorActionPreference = 'Stop'
$P = $PSScriptRoot
$PY = Join-Path $P '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
Push-Location (Join-Path $P 'src\C_raw')
try {
    if ($Collect) { & $PY collect.py; & $PY apply_patches.py }
    & $PY materialize.py
    & $PY -u run_all.py --stages $Stages
} finally { Pop-Location }
