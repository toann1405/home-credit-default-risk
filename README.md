# 🏦 Home Credit Default Risk: Credit Risk Scoring

Dự án phân tích và xây dựng mô hình Học máy nhằm dự đoán rủi ro vỡ nợ (Default Risk) của khách hàng vay vốn tại Home Credit. Đây là một dự án MLOps và Data Science được thiết kế để chuẩn hóa việc cộng tác nhóm trên luồng dữ liệu lõi lớn.

## 📋 Tổng quan dự án
Mục tiêu cốt lõi của dự án là phân cấp nhóm rủi ro: đảm bảo những khách hàng cá nhân có khả năng thanh toán không bị từ chối tín dụng, đồng thời dự báo chính xác các khoản vay rủi ro cao. Đặc điểm chính của pipeline dự án:
- Phân tách và tổng hợp dữ liệu từ 3 nhánh lớn: khoản vay hiện tại (`application`), lịch sử tín dụng tại các tổ chức khác (`bureau`), và lịch sử trả góp nội bộ (`installments_payments`).
- Triển khai **Downscoping Framework** để chặn đứng tình trạng bùng nổ RAM (OOM) khi làm việc với Dữ liệu lớn bằng Python/Pandas truyền thống.

## 🗂️ Cấu trúc thư mục (Folder Structure)

Dự án tuân theo chuẩn hóa quản trị Data Science:
```plaintext
├── data/
│   ├── raw/                 # Dữ liệu CSV thô (⚠ KHÔNG push lên Git)
│   └── processed/           # Dữ liệu đã Feature Engineering (Parquet/CSV)
├── notebooks/               # Jupyter Notebooks thực thi Pipeline
│   ├── 01_eda_application.ipynb   # EDA & Downscoping nhánh Application gốc
│   ├── 02_eda_bureau.ipynb        # EDA nhánh Tín dụng ngoài Bureau
│   ├── 03_eda_installments.ipynb  # EDA nhánh Trả góp nội bộ
│   └── 04_model.ipynb                     # Quá trình Modeling, Tuning & Feature Selection
├── src/                     # Source code refactor thành các module Python sạch (Tối ưu OOP)
├── app/                     # (Optional) Tương lai triển khai API / Ứng dụng real-time
├── reports/                 # Artifacts từ mô hình, đồ thị phân tích Exploratory (EDA)
├── requirements.txt         # Package Manifest
└── README.md                # Lõi tài liệu dự án
```

## ⚙️ Chiến lược Xử lí Dữ liệu (Downscoping Framework)
Mỗi một nhánh dữ liệu trong `notebooks/` đều được tự động làm sạch sâu (Downscope) ở những cell đầu tiên theo **4 Tiêu chí Cốt lõi** trước khi kết hợp bằng thao tác `groupby() + merge()`:
1. **Missing Ratio**: Tiêu hủy bộ đặc tính khuyết dữ liệu trầm trọng (>= 45%).
2. **Zero Variance**: Lược bỏ cột hằng số chỉ có tác dụng một giá trị xuyên suốt.
3. **Data Noise**: Ngăn chặn rác tạp âm (Cờ liên lạc, Mã hành chính, Dữ liệu đã vượt quá 3 năm lịch sử).
4. **Data Leakage & Multicollinearity**: Lọc bỏ sự lặp lại quá mức của dữ liệu (Ví dụ: 3 biến thể AVG, MODE, MEDI của đặc tính nhà ở), hoặc yếu tố rò rỉ điểm đóng nợ.

## 🛠 Hướng dẫn Cài đặt & Làm việc nhóm (Team Setup Guide)

### 1. Môi trường Python (Khuyến nghị Conda)
Trong Terminal, gõ các lệnh sau để khởi tạo môi trường phân tích y hệt nhau, tránh xung đột phiên bản máy người này với máy người khác:
```bash
# Clone source code (Chưa bao gồm Data)
git clone https://github.com/toann1405/home-credit-default-risk.git
cd home-credit-default-risk

# Tạo môi trường độc lập
conda create -n home-credit python=3.10
conda activate home-credit

# Cài đặt danh sách thư viện (Bao gồm Pandas, LightGBM, XGBoost, SHAP...)
pip install -r requirements.txt
```

### 2. Định tuyến Dữ Liệu (The Data)
**LƯU Ý:** Do file CSV nội bộ nặng nhiều GB, **TUYỆT ĐỐI KHÔNG DÙNG GIT ĐỂ ĐẨY DATA**. 
Tải từ Google Drive

