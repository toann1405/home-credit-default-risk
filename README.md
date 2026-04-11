# 🏦 Home Credit Default Risk: Credit Risk Scoring

Dự án phân tích và xây dựng Hệ thống Học máy nhằm dự đoán rủi ro vỡ nợ (Default Risk) của khách hàng vay vốn tại Home Credit. Đây là một dự án hoàn chỉnh bao quát toàn bộ vòng đời (End-to-End) từ việc tiền xử lý dữ liệu lớn, Feature Engineering, tối ưu siêu tham số, cho đến xây dựng các mô hình Machine Learning / Deep Learning mạnh mẽ nhằm phân loại rủi ro tín dụng.

## Tổng quan dự án

Mục tiêu cốt lõi của dự án là thiết lập một mô hình phân cấp rủi ro tín dụng linh hoạt và chính xác: đảm bảo những khách hàng cá nhân có khả năng thanh toán không bị hệ thống từ chối tín dụng oan (False Positives), đồng thời nhận diện trước và chặn đứng những hồ sơ có tỷ lệ vỡ nợ cao.

**Đặc điểm nổi bật của pipeline dự án:**
- Phân tách và tổng hợp dữ liệu từ 3 nhánh lớn: khoản vay hiện tại (`application`), lịch sử tín dụng tại các tổ chức khác (`bureau`), và lịch sử trả góp nội bộ (`installments_payments`).
- Module hoá toàn bộ quy trình Feature Engineering (được tái cấu trúc vào thư mục `src/`) nhằm đảm bảo khả năng tái sử dụng giữa tập Train và tập Test.
- Quy trình Modeling kết hợp nhiều kiến trúc: **Logistic Regression, Random Forest, XGBoost, LightGBM**, cũng như mô hình mạng nơ-ron **MLP** (Multi-Layer Perceptron), được tối ưu hoá siêu tham số hoàn toàn tự động thông qua **Optuna**.
- Ứng dụng **Stacking Ensemble** để gia tăng độ ổn định của dự đoán và nâng cao chỉ số ROC-AUC.

## Cấu trúc thư mục (Folder Structure)

```plaintext
├── data/
│   ├── raw/                       # Dữ liệu CSV bản gốc (Không push lên Git)
│   ├── processed/                 # Dữ liệu đã Feature Engineering sẵn sàng để train (Parquet/CSV)
|   └── submissions/               # Các file submissions nộp lên Kaggle 
├── notebooks/                     # Jupyter Notebooks minh hoạ toàn bộ Pipeline
│   ├── 01_eda_application.ipynb   # EDA & Downscoping nhánh Application gốc
│   ├── 02_eda_bureau.ipynb        # EDA nhánh Tín dụng ngoài Bureau
│   ├── 03_eda_installments.ipynb  # EDA nhánh Trả góp nội bộ
│   ├── 04_feature_engineering.ipynb # Quy trình tạo lập đặc trưng (Tích hợp nguồn & tạo biến)
│   └── 05_modeling.ipynb          # Huấn luyện mô hình, Optuna Tuning, Test & Inference
├── src/                           # Mã nguồn lõi (Refactor OOP và Functions)
│   └── features/                  
│       └── build_features.py      # Module kịch bản làm sạch và biến đổi dữ liệu tái sử dụng
├── requirements.txt               # Danh sách packages cài đặt
└── README.md                      # Lõi tài liệu dự án
```


## Hướng dẫn Cài đặt & Sử dụng 

### 1. Môi trường Python (Khuyến nghị Conda)

Mở Terminal và gõ các lệnh sau để khởi tạo môi trường Python chuẩn, tránh xung đột về package so với hệ điều hành:

```bash
# Clone source code 
git clone https://github.com/toann1405/home-credit-default-risk.git
cd home-credit-default-risk

# Tạo môi trường độc lập (Python 3.10)
conda create -n home-credit python=3.10
conda activate home-credit

# Cài đặt danh sách thư viện (Bao gồm Pandas, LightGBM, XGBoost, PyTorch, Optuna...)
pip install -r requirements.txt
```

### 2. Định tuyến Dữ Liệu (The Data)

**LƯU Ý:** Vì tập CSV tổng rất nặng (hàng GB) nên nhóm quyết định không đẩy nhóm dữ liệu gốc `data/raw/*` lên git.
Tải bộ dữ liệu gốc tại [Home Credit Default Risk trên Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data), sau đó giải nén trọn vẹn vào thư mục `data/raw/` trước khi bắt đầu chạy các notebook.

### 3. Vận hành luồng Notebook

Thực thi dự án theo đúng trình tự đánh số:
1. Chạy các file `01, 02, 03 EDA` để thấu hiểu dữ liệu và sinh các insight đồ thị.
2. Chạy `04_feature_engineering.ipynb` để module hóa và đẩy dữ liệu chuẩn ra `data/processed/`.
3. Chạy cuối cùng `05_modeling.ipynb` để tiến hành fit và tuning đa mô hình, cuối cùng trích xuất kết quả phân loại chuẩn xác trên tập Testing.

## Kết quả (Results)

Tuyệt đại đa số các model đạt AUC_ROC ở mức cạnh tranh rất tốt trên tập kiểm thử chéo và Leaderboard, khẳng định được vai trò quan trọng của nhóm đặc trưng hành vi Trễ hẹn và Trả thiếu rút ra từ `installments_payments` và dư nợ `bureau`. Chi tiết Feature Importance đã được lưu tại folder `reports/`.
