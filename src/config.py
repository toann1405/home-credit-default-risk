"""
Cấu hình đường dẫn tập trung MỘT chỗ.

Vì sao tách riêng file này?
- Dữ liệu đã xử lý (parquet), model, log khá nặng; ổ C: của máy dev gần đầy nên
  mặc định ta để chúng ngay trong repo (data/processed, artifacts/, logs/ — đã .gitignore).
- Mọi script / notebook / app đều import đường dẫn từ đây. Muốn đổi chỗ lưu artifacts/
  và logs/ chỉ cần sửa DEFAULT_OUTPUT_ROOT hoặc đặt biến môi trường HC_OUTPUT_ROOT
  (data/processed luôn nằm trong repo).
"""
import os
from pathlib import Path

# Thư mục gốc của repo (src/ nằm ngay dưới repo)
REPO_ROOT = Path(__file__).resolve().parents[1]

# Dữ liệu CSV gốc từ Kaggle vẫn để trong repo (đã được .gitignore)
RAW_DIR = REPO_ROOT / "data" / "raw"

# Nơi lưu output nặng. Ưu tiên biến môi trường để người khác clone repo vẫn chạy được.
DEFAULT_OUTPUT_ROOT = str(REPO_ROOT)  # để chung trong repo cho dễ quản lý
OUTPUT_ROOT = Path(os.environ.get("HC_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))

PROCESSED_DIR = REPO_ROOT / "data" / "processed"   # train/test_engineered.parquet, để chung trong repo (đã .gitignore)
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"   # model, OOF, holdout, config cho app
LOGS_DIR = OUTPUT_ROOT / "logs"             # log của các job chạy nền

# Hằng số dùng chung để mọi bước tái lập được (reproducible)
RANDOM_STATE = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"


def processed_path(split: str) -> Path:
    """Đường dẫn parquet đặc trưng, ví dụ processed_path('train')."""
    return PROCESSED_DIR / f"{split}_engineered.parquet"


def artifacts_dir() -> Path:
    """Thư mục artifact của lần huấn luyện (models, OOF, checkpoint, Optuna).

    Bản chạy thử (`python -m src.train --smoke`) ghi vào artifacts/smoke/
    để không ghi đè bản chính.
    """
    # #region agent log
    import json as _json
    import time as _time
    try:
        with open(r"d:\STUDY\DM\BTL\home-credit-default-risk\.cursor\debug-d444c1.log", "a", encoding="utf-8") as _df:
            _df.write(_json.dumps({"sessionId": "d444c1", "runId": "pre-fix", "hypothesisId": "C", "location": "src/config.py:artifacts_dir", "message": "current artifacts_dir entered", "data": {"file": str(Path(__file__).resolve()), "return": str(ARTIFACTS_DIR)}, "timestamp": int(_time.time() * 1000)}) + "\n")
    except Exception:
        pass
    # #endregion
    return ARTIFACTS_DIR


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, ARTIFACTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
