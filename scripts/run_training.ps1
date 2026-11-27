# Chạy toàn bộ huấn luyện ở chế độ nền (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File scripts\run_training.ps1
# Huấn luyện toàn bộ mô hình (Optuna: LGBM 50 trial, XGB 20 trial vì XGB chậm hơn ~3 lần; stacking; thí nghiệm chọn đặc trưng).
# Log chi tiết: <HC_OUTPUT_ROOT>\logs\train_v2.log
# Ghi chú: dùng Start-Process để chuyển stdout/stderr ra file; trong PowerShell 5.1,
# toán tử *> biến mọi dòng stderr (log của Python) thành lỗi và có thể dừng script.
param(
    [string]$Python = "C:\Users\Administrator\anaconda3\envs\home-credit\python.exe",
    [int]$NJobs = 6
)
$repo = Split-Path -Parent $PSScriptRoot
$outRoot = if ($env:HC_OUTPUT_ROOT) { $env:HC_OUTPUT_ROOT } else { (Resolve-Path "$PSScriptRoot\..").Path }
$logs = Join-Path $outRoot "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Invoke-Step([string]$name, [string[]]$arguments) {
    $p = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $repo `
        -RedirectStandardOutput (Join-Path $logs "$name.stdout.txt") `
        -RedirectStandardError (Join-Path $logs "$name.stderr.txt") `
        -NoNewWindow -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "$name failed (exit $($p.ExitCode))" }
}

Invoke-Step "run_v2" @("-m", "src.train", "--version", "v2", "--tune", "--n-trials-xgb", "20", "--stacking", "--fs", "--n-jobs", "$NJobs")
