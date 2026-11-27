# 🏦 Home Credit Default Risk: Credit Risk Scoring

Dự án khai phá dữ liệu dự đoán rủi ro vỡ nợ (Default Risk) của khách hàng vay vốn tại Home Credit, theo quy trình CRISP-DM: hiểu dữ liệu & EDA → tiền xử lý & tạo đặc trưng → mô hình & đánh giá → giải thích mô hình → ứng dụng demo.

## Tổng quan

- Dữ liệu từ 5 bảng: `application`, `bureau`, `installments_payments`, `previous_application`, `POS_CASH_balance`.
- Hai bộ đặc trưng để so sánh (ablation): **v1** (application + bureau + installments, bản cũ) và **v2** (thêm previous_application, POS_CASH, đặc trưng theo cửa sổ thời gian, `CREDIT_DOWNPAYMENT`).
- Mô hình: Logistic Regression (baseline), Random Forest, MLP, XGBoost, LightGBM, Stacking (LogReg trên OOF của XGB + LGBM). Optuna tune LightGBM/XGBoost.
- Đánh giá: 20% holdout tách trước mọi bước; 5-fold Stratified CV trên phần còn lại; AUC, Gini, KS, PR-AUC, F1/Precision/Recall, confusion matrix; chọn ngưỡng theo chi phí FP/FN.
- Giải thích: gain importance, permutation importance (holdout), SHAP (TreeExplainer).
- Ứng dụng: Streamlit – chọn/sửa hồ sơ → xác suất vỡ nợ (PD) → điểm 300–850 (**mô phỏng, không phải FICO**) → Duyệt / Xem xét / Từ chối → SHAP waterfall.

## Cấu trúc thư mục

```plaintext
├── app/
│   └── streamlit_app.py           # Demo chấm điểm
├── data/
│   ├── raw/                       # CSV gốc từ Kaggle (không push lên Git)
│   └── processed/                 # Parquet v1 cũ (Git LFS) – chỉ đọc
├── notebooks/
│   ├── 01_eda_application.ipynb
│   ├── 02_eda_bureau.ipynb
│   ├── 03_eda_installments.ipynb
│   ├── 04_feature_engineering.ipynb   # Trình bày + kiểm tra đặc trưng v1→v2
│   ├── 05_modeling.ipynb              # Thiết kế CV/holdout, Optuna, kết quả, ablation
│   ├── 06_evaluation.ipynb            # Đa chỉ số, ROC/PR/KS, hiệu chỉnh, ngưỡng chi phí, thang điểm
│   └── 07_explainability.ipynb        # Gain vs split, permutation, SHAP
├── scripts/
│   └── run_training.ps1           # Chạy huấn luyện v2 rồi v1 ở chế độ nền
├── src/
│   ├── config.py                  # MỘT chỗ cấu hình đường dẫn output
│   ├── build_features.py          # Tạo đặc trưng (v1/v2)
│   ├── run_features.py            # Job tạo parquet v2 (có log)
│   ├── pipelines.py               # Pipeline tiền xử lý chống rò rỉ
│   ├── metrics.py                 # AUC, Gini, KS, PR-AUC, F1, ngưỡng chi phí
│   ├── scoring.py                 # PD -> điểm 300–850 (mô phỏng)
│   └── train.py                   # Holdout, Optuna, 5-fold OOF, fit cuối, artifact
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

Parquet đã xử lý, model, dự đoán OOF/holdout và log khá nặng nên được lưu **ngoài repo**. Đường dẫn khai báo trong `src/config.py`:

- Mặc định: `D:\home-credit-artifacts\{processed,artifacts,logs}`
- Đổi chỗ lưu: đặt biến môi trường `HC_OUTPUT_ROOT`, ví dụ PowerShell `$env:HC_OUTPUT_ROOT = "E:\hc-out"`, hoặc sửa `DEFAULT_OUTPUT_ROOT`.

## Chạy lại toàn bộ

Mọi lệnh chạy từ thư mục gốc repo, trong env `home-credit`.

```bash
# 1. Tạo đặc trưng v2 (+ sao lưu v1)                     log: logs/features_v2.log
python -m src.run_features

# 2. Huấn luyện (chạy lâu: Optuna 50 trial x 2 mô hình + 5-fold 5 mô hình x 2 bộ đặc trưng)
powershell -ExecutionPolicy Bypass -File scripts\run_training.ps1
#    tương đương:
#    python -m src.train --version v2 --tune --stacking --fs --n-jobs 6
#    python -m src.train --version v1 --params-from v2 --stacking --n-jobs 6
#    (kiểm tra code nhanh, không dùng số liệu: python -m src.train --version v2 --tune --smoke)

# 3. Notebook 04 → 05 → 06 (tạo scoring_config.json, calibrator) → 07 (SHAP, mẫu cho app)

# 4. Ứng dụng
streamlit run app/streamlit_app.py
```

## Kết quả

> Bảng dưới đây sẽ được điền từ `artifacts/v{1,2}/metrics_summary.json` sau khi chạy bước 2 (chưa chạy với quy trình mới). Không điền số ước lượng.

| Mô hình | Bộ đặc trưng | OOF AUC | Holdout AUC | Holdout Gini | Holdout KS | Holdout PR-AUC | Holdout F1 |
|---|---|---|---|---|---|---|---|
| … | v1 / v2 | | | | | | |

Tham khảo (quy trình **cũ**, không holdout, tuning có rò rỉ tiền xử lý — không so trực tiếp với bảng trên): 5-fold CV ROC-AUC trên toàn bộ train: Stacking 0.7838, LightGBM 0.7831, XGBoost 0.7825, Logistic Regression 0.7666, MLP 0.7632, Random Forest 0.7532.

## Tài liệu tham khảo

- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS. arXiv:1705.07874.
- scikit-learn: [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html), [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
- Home Credit Default Risk – 1st place solution writeup (Kaggle), ý tưởng các tỉ lệ tín dụng.

## Kê khai sử dụng công cụ AI

> _Phần này do sinh viên tự điền: công cụ AI đã dùng, dùng cho phần nào (ví dụ: gợi ý cấu trúc code, rà soát lỗi rò rỉ dữ liệu, viết chú thích), và phần nào do sinh viên tự thực hiện/kiểm chứng._
