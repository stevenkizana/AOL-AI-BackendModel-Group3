# Retrain model SIGNLY BiLSTM + Attention (43 kosakata) bersama rekaman lokal (data/manifest_own.csv).
# Pemakaian (dari folder ml/):
#   powershell -ExecutionPolicy Bypass -File scripts\retrain_own.ps1
# Artefak lama di ml/artifacts/ otomatis di-backup ke ml/runs/artifacts_backup_<waktu>/.
$ErrorActionPreference = "Stop"

$pyCandidates = @(
    "..\backend\.venv\Scripts\python.exe",
    ".venv\Scripts\python.exe",
    "python"
)
$py = $pyCandidates | Where-Object { $_ -eq "python" -or (Test-Path $_) } | Select-Object -First 1
Write-Host "Using Python: $py"

if (-not (Test-Path "data\manifest_own.csv")) {
    throw "data\manifest_own.csv tidak ditemukan - rekam dulu dengan: $py scripts\live_demo.py --record 10"
}

$own = & $py -c "import pandas as pd; m=pd.read_csv('data/manifest_own.csv'); print(','.join(map(str, sorted(m.signer.unique()))))"
& $py -c "import pandas as pd; m=pd.read_csv('data/manifest_own.csv'); print(m.groupby('signer').label.agg(['count','nunique']).rename(columns={'count':'clips','nunique':'words'}))"
$signers = "[1,2,3,4,$own]"
Write-Host "LOSO signers: $signers"

New-Item -ItemType Directory -Force -Path "runs" | Out-Null
$log = "runs\retrain_bilstm_own.log"

& $py -m bisindo.pipeline `
    --stage all `
    --model bilstm `
    --prefix bilstm_own `
    --skip-extract `
    --set "eval.loso_signers=$signers" `
    2>&1 | Tee-Object -FilePath $log

if ($LASTEXITCODE -ne 0) {
    throw "Pipeline retrain gagal (lihat $log)"
}

& $py -m pytest tests\test_predict.py -q -p no:warnings
if ($LASTEXITCODE -ne 0) {
    throw "Test kontrak Predictor gagal pasca-ekspor"
}

Write-Host "Selesai! Uji live: $py scripts\live_demo.py --target 0"
