# Chạy toàn bộ huấn luyện ở chế độ nền (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File scripts\run_training.ps1
# LightGBM dùng lại tham số đã tune (artifacts\v2\best_params.json); tune XGBoost 20 trial Optuna
# (artifacts\v2\optuna.db) và Random Forest 12 vòng RandomizedSearchCV
# (artifacts\v2\rf_search_results.csv; nếu best_params.json đã có khóa rf thì bỏ qua).
# 5-fold + fit cuối + holdout cho LGBM, XGB, LogReg, RF, MLP; thí nghiệm chọn đặc trưng
# (bỏ cột gain = 0 của LGBM).
# CHECKPOINT: mỗi mô hình xong được lưu ở artifacts\v2\checkpoints\<model>\. Nếu job bị dừng,
# chạy lại ĐÚNG lệnh này: mô hình đã xong được bỏ qua, Optuna chạy nốt số trial còn thiếu.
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

Invoke-Step "train" @("-m", "src.train", "--fs", "--n-jobs", "$NJobs")
