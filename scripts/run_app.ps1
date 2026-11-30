# Chạy demo Streamlit bằng env home-credit (có lightgbm, đúng lúc load model).
#   powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
# Không dùng `streamlit` trên PATH nếu nó trỏ tới Anaconda base — sẽ báo thiếu lightgbm.
# Lỗi đó không phải do chuyển repo sang ổ D.
param(
    [string]$Python = "C:\Users\Administrator\anaconda3\envs\home-credit\python.exe"
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
& $Python -m streamlit run app/streamlit_app.py
