"""
Cấu hình đường dẫn tập trung MỘT chỗ.

Vì sao tách riêng file này?
- Dữ liệu đã xử lý (parquet), model, log khá nặng; ổ C: của máy dev gần đầy nên
  mặc định ta để chúng ngay trong repo (data/processed, artifacts/, logs/ — đã .gitignore).
- Mọi script / notebook / app đều import đường dẫn từ đây, nên muốn đổi chỗ lưu
  chỉ cần sửa DEFAULT_OUTPUT_ROOT hoặc đặt biến môi trường HC_OUTPUT_ROOT.
"""
import os
from pathlib import Path

# Thư mục gốc của repo (src/ nằm ngay dưới repo)
REPO_ROOT = Path(__file__).resolve().parents[1]

# Dữ liệu CSV gốc từ Kaggle vẫn để trong repo (đã được .gitignore)
RAW_DIR = REPO_ROOT / "data" / "raw"

# Bản parquet v1 cũ (được theo dõi bằng Git LFS) — chỉ đọc, KHÔNG ghi đè
LEGACY_PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Nơi lưu output nặng. Ưu tiên biến môi trường để người khác clone repo vẫn chạy được.
DEFAULT_OUTPUT_ROOT = str(REPO_ROOT)  # để chung trong repo cho dễ quản lý
OUTPUT_ROOT = Path(os.environ.get("HC_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))

PROCESSED_DIR = REPO_ROOT / "data" / "processed"   # train/test_engineered_v2.parquet, để chung trong repo (đã .gitignore)
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"   # model, OOF, holdout, config cho app
LOGS_DIR = OUTPUT_ROOT / "logs"             # log của các job chạy nền

# Hằng số dùng chung để mọi bước tái lập được (reproducible)
RANDOM_STATE = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"


def processed_path(split: str, version: str) -> Path:
    """Đường dẫn parquet, ví dụ processed_path('train', 'v2')."""
    return PROCESSED_DIR / f"{split}_engineered_{version}.parquet"


def artifacts_dir(version: str) -> Path:
    """Mỗi bộ đặc trưng (v1/v2) có thư mục artifact riêng để so sánh ablation."""
    return ARTIFACTS_DIR / version


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, ARTIFACTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
