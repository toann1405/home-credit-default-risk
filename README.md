# 🏦 Home Credit Default Risk: Credit Risk Scoring

Dự án khai phá dữ liệu dự đoán rủi ro vỡ nợ (Default Risk) của khách hàng vay vốn tại Home Credit, theo quy trình CRISP-DM: hiểu dữ liệu & EDA → tiền xử lý & tạo đặc trưng → mô hình & đánh giá → giải thích mô hình → ứng dụng demo.

## Tổng quan

- Dữ liệu từ 5 bảng: `application`, `bureau`, `installments_payments`, `previous_application`, `POS_CASH_balance`.
- Đặc trưng: tổng hợp theo khách hàng từ cả 5 bảng, gồm hành vi trả nợ gần đây (cửa sổ 365/180/90 ngày, N kỳ cuối), lịch sử hồ sơ cũ (duyệt/từ chối, 3/5 hồ sơ gần nhất), quá hạn POS/tiền mặt, `CREDIT_DOWNPAYMENT`.
- Mô hình: Logistic Regression (baseline), Random Forest, MLP, XGBoost, LightGBM; thí nghiệm chọn đặc trưng (bỏ cột gain = 0 của LGBM). Optuna (TPE) tune LightGBM/XGBoost; RandomizedSearchCV tune Random Forest.
- Đánh giá: 20% holdout tách trước mọi bước; 5-fold Stratified CV trên phần còn lại; AUC, Gini, KS, PR-AUC, F1/Precision/Recall, confusion matrix; chọn ngưỡng theo chi phí FP/FN.
- Giải thích: gain importance, permutation importance (holdout), SHAP (TreeExplainer).
- Ứng dụng: Streamlit, hai chế độ: (1) chọn/sửa khách holdout, (2) form **Hồ sơ mới** (thin-file). Ra xác suất vỡ nợ (PD) → điểm 300–850 (**mô phỏng, không phải FICO**) → Duyệt / Xem xét / Từ chối → SHAP waterfall.

## Cấu trúc thư mục

```plaintext
├── app/
│   └── streamlit_app.py           # Demo: holdout what-if + form hồ sơ mới
├── data/
│   ├── raw/                       # CSV gốc từ Kaggle (không push lên Git)
│   └── processed/                 # Parquet đặc trưng do src.run_features tạo (*_v2.parquet, .gitignore)
├── notebooks/
│   ├── 01_eda_application.ipynb
│   ├── 02_eda_bureau.ipynb
│   ├── 03_eda_installments.ipynb
│   ├── 04_feature_engineering.ipynb   # Trình bày + kiểm tra đặc trưng
│   ├── 04b_woe_iv.ipynb               # WoE / IV trên phần train (không rò rỉ holdout)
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
│   ├── woe_iv.py                  # Bin, WoE, IV (Siddiqi 2006)
│   ├── app_input.py               # Mặc định train + ghép hồ sơ mới (thin-file)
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

# 3. Notebook 04 → 04b (WoE/IV) → 05 → 06 (tạo scoring_config.json, calibrator) → 07 (SHAP, mẫu cho app)
#    python -m src.app_input   # tạo artifacts/v2/app_defaults.json (cần cho chế độ Hồ sơ mới)

# 4. Ứng dụng (phải dùng env home-credit vì model LightGBM cần gói lightgbm)
conda activate home-credit
python -m streamlit run app/streamlit_app.py
#    hoặc: powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
#    Đừng chạy streamlit từ Anaconda base (thiếu lightgbm). Không liên quan đến việc chuyển repo sang ổ D.
```

## Kết quả

Số liệu lấy từ `artifacts/v2/metrics_summary.json` sau lần huấn luyện `python -m src.train --fs --n-jobs 6` (xong 00:21:52, 28/11/2026, UTC+7). Tập: 246.008 train / 61.503 holdout, 297 đặc trưng (đã bỏ 20 cột thiếu > 60% trên phần train). Ngưỡng F1 chọn trên OOF rồi áp nguyên lên holdout.

**Holdout**

| Mô hình | AUC | Gini | KS | PR-AUC | F1 | Precision | Recall | Ngưỡng | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LightGBM (rút gọn, 259 đặc trưng) | 0.7953 | 0.5905 | 0.4473 | 0.2981 | 0.3520 | 0.2732 | 0.4947 | 0.6556 | 50003 / 6535 / 2509 / 2456 |
| LightGBM | 0.7947 | 0.5893 | 0.4469 | 0.2967 | 0.3494 | 0.2853 | 0.4506 | 0.6790 | 50934 / 5604 / 2728 / 2237 |
| XGBoost | 0.7936 | 0.5871 | 0.4472 | 0.2946 | 0.3505 | 0.2855 | 0.4538 | 0.6789 | 50900 / 5638 / 2712 / 2253 |
| Logistic Regression | 0.7794 | 0.5589 | 0.4303 | 0.2667 | 0.3309 | 0.2641 | 0.4427 | 0.6824 | 50414 / 6124 / 2767 / 2198 |
| MLP | 0.7735 | 0.5470 | 0.4172 | 0.2563 | 0.3225 | 0.2433 | 0.4783 | 0.1667 | 49150 / 7388 / 2590 / 2375 |
| Random Forest | 0.7709 | 0.5418 | 0.4065 | 0.2574 | 0.3197 | 0.2492 | 0.4455 | 0.5341 | 49875 / 6663 / 2753 / 2212 |

AUC OOF (5-fold): LightGBM rút gọn 0.7904, LightGBM 0.7904, XGBoost 0.7889, LogReg 0.7762, MLP 0.7705, RF 0.7666. Holdout cao hơn OOF khoảng 0.003–0.005 (không có dấu hiệu overfit). CV 5-fold ổn định (độ lệch chuẩn AUC khoảng 0.001–0.002).

**Tune siêu tham số** (3-fold AUC trên phần train):
- LightGBM (Optuna 50 trial, dùng lại): best 0.78916; 2502 cây, learning_rate ≈ 0.0227, max_depth=3, num_leaves=26.
- XGBoost (Optuna 20 trial): best 0.78811 (trial 20); 1040 cây, learning_rate ≈ 0.0450, max_depth=3, min_child_weight=25, subsample ≈ 0.7915, colsample_bytree ≈ 0.6878, gamma ≈ 2.720.
- Random Forest (RandomizedSearchCV 12 vòng): best 0.76595; n_estimators=200, max_depth=16, min_samples_leaf=50, max_features=0.3, max_samples=0.9 (thời gian tìm kiếm 43.5 phút).

Thời gian lần chạy hoàn tất (có resume): 123.1 phút, cộng dồn trong `timings.json`: Optuna LGBM 69.6 phút, Optuna XGB 105.9 phút, RF search 43.5 phút.

## Tài liệu tham khảo

- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS. arXiv:1705.07874.
- scikit-learn: [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html), [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
- Home Credit Default Risk – 1st place solution writeup (Kaggle), ý tưởng các tỉ lệ tín dụng.

## Kê khai sử dụng công cụ AI

> _Phần này do sinh viên tự điền: công cụ AI đã dùng, dùng cho phần nào (ví dụ: gợi ý cấu trúc code, rà soát lỗi rò rỉ dữ liệu, viết chú thích), và phần nào do sinh viên tự thực hiện/kiểm chứng._
