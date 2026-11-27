# 🏦 Home Credit Default Risk: Credit Risk Scoring

Dự án khai phá dữ liệu dự đoán rủi ro vỡ nợ (Default Risk) của khách hàng vay vốn tại Home Credit, theo quy trình CRISP-DM: hiểu dữ liệu & EDA → tiền xử lý & tạo đặc trưng → mô hình & đánh giá → giải thích mô hình → ứng dụng demo.

## Tổng quan

- Dữ liệu từ 5 bảng: `application`, `bureau`, `installments_payments`, `previous_application`, `POS_CASH_balance`.
- Đặc trưng: tổng hợp theo khách hàng từ cả 5 bảng, gồm hành vi trả nợ gần đây (cửa sổ 365/180/90 ngày, N kỳ cuối), lịch sử hồ sơ cũ (duyệt/từ chối, 3/5 hồ sơ gần nhất), quá hạn POS/tiền mặt, `CREDIT_DOWNPAYMENT`.
- Mô hình: Logistic Regression (baseline), Random Forest, MLP, XGBoost, LightGBM; thí nghiệm chọn đặc trưng (bỏ cột gain = 0 của LGBM). Optuna (TPE) tune LightGBM/XGBoost; RandomizedSearchCV tune Random Forest.
- Đánh giá: 20% holdout tách trước mọi bước; 5-fold Stratified CV trên phần còn lại; AUC, Gini, KS, PR-AUC, F1/Precision/Recall, confusion matrix; chọn ngưỡng theo chi phí FP/FN.
- Giải thích: gain importance, permutation importance (holdout), SHAP (TreeExplainer).
- Ứng dụng: Streamlit – chọn/sửa hồ sơ → xác suất vỡ nợ (PD) → điểm 300–850 (**mô phỏng, không phải FICO**) → Duyệt / Xem xét / Từ chối → SHAP waterfall.

## Cấu trúc thư mục

```plaintext
├── app/
│   └── streamlit_app.py           # Demo chấm điểm
├── data/
│   ├── raw/                       # CSV gốc từ Kaggle (không push lên Git)
│   └── processed/                 # Parquet đặc trưng do src.run_features tạo (*_v2.parquet, .gitignore)
├── notebooks/
│   ├── 01_eda_application.ipynb
│   ├── 02_eda_bureau.ipynb
│   ├── 03_eda_installments.ipynb
│   ├── 04_feature_engineering.ipynb   # Trình bày + kiểm tra đặc trưng
│   ├── 05_modeling.ipynb              # Thiết kế CV/holdout, Optuna, kết quả
│   ├── 06_evaluation.ipynb            # Đa chỉ số, ROC/PR/KS, hiệu chỉnh, ngưỡng chi phí, thang điểm
│   └── 07_explainability.ipynb        # Gain vs split, permutation, SHAP
├── scripts/
│   └── run_training.ps1           # Chạy huấn luyện ở chế độ nền
├── src/
│   ├── config.py                  # MỘT chỗ cấu hình đường dẫn output
│   ├── build_features.py          # Tạo đặc trưng
│   ├── run_features.py            # Job tạo parquet đặc trưng (có log)
│   ├── pipelines.py               # Pipeline tiền xử lý chống rò rỉ
│   ├── metrics.py                 # AUC, Gini, KS, PR-AUC, F1, ngưỡng chi phí
│   ├── scoring.py                 # PD -> điểm 300–850 (mô phỏng)
│   └── train.py                   # Holdout, Optuna, 5-fold OOF, fit cuối, checkpoint, artifact
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
git clone https://github.com/toann1405/home-credit-default-risk.git
cd home-credit-default-risk
conda create -n home-credit python=3.10
conda activate home-credit
pip install -r requirements.txt
```

Tải dữ liệu tại [Home Credit Default Risk trên Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) và giải nén vào `data/raw/` (cần: `application_train/test.csv`, `bureau.csv`, `installments_payments.csv`, `previous_application.csv`, `POS_CASH_balance.csv`).

### Nơi lưu output (cấu hình một chỗ)

Parquet đã xử lý, model, dự đoán OOF/holdout và log khá nặng nên **không commit** (đã .gitignore). Đường dẫn khai báo trong `src/config.py`:

- Mặc định: ngay trong repo: `data/processed/`, `artifacts/`, `logs/` (đều đã .gitignore)
- Đổi chỗ lưu `artifacts/` và `logs/`: đặt biến môi trường `HC_OUTPUT_ROOT`, ví dụ PowerShell `$env:HC_OUTPUT_ROOT = "E:\hc-out"`, hoặc sửa `DEFAULT_OUTPUT_ROOT` (`data/processed/` luôn nằm trong repo).

## Chạy lại toàn bộ

Mọi lệnh chạy từ thư mục gốc repo, trong env `home-credit`.

```bash
# 1. Tạo đặc trưng                                       log: logs/features_v2.log
python -m src.run_features

# 2. Huấn luyện (chạy lâu: Optuna XGB 20 trial + RandomizedSearchCV RF 12 vòng + 5-fold 5 mô hình + chọn đặc trưng)
#    LightGBM dùng lại tham số đã tune trong artifacts/v2/best_params.json.
#    RF: nếu best_params.json đã có khóa rf thì bỏ qua bước tìm kiếm (muốn tune lại: xóa khóa đó).
#    Có checkpoint: bị dừng giữa chừng thì chạy lại ĐÚNG lệnh này, mô hình đã xong sẽ được bỏ qua.
powershell -ExecutionPolicy Bypass -File scripts\run_training.ps1
#    tương đương: python -m src.train --fs --n-jobs 6
#    chạy lại tất cả mô hình từ đầu: thêm --no-resume
#    (kiểm tra code nhanh, không dùng số liệu: python -m src.train --fs --smoke)

# 3. Notebook 04 → 05 → 06 (tạo scoring_config.json, calibrator) → 07 (SHAP, mẫu cho app)

# 4. Ứng dụng
streamlit run app/streamlit_app.py
```

## Kết quả

> Sẽ được điền từ `artifacts/v2/metrics_summary.json` sau khi huấn luyện xong. Không điền số ước lượng.

## Tài liệu tham khảo

- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS. arXiv:1705.07874.
- scikit-learn: [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html), [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
- Home Credit Default Risk – 1st place solution writeup (Kaggle), ý tưởng các tỉ lệ tín dụng.

## Kê khai sử dụng công cụ AI

> _Phần này do sinh viên tự điền: công cụ AI đã dùng, dùng cho phần nào (ví dụ: gợi ý cấu trúc code, rà soát lỗi rò rỉ dữ liệu, viết chú thích), và phần nào do sinh viên tự thực hiện/kiểm chứng._
