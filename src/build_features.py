import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


def create_app_features(df):
    """
    Tạo các features bổ sung (Domain features) cho bảng application.
    """
    df = df.copy()
    
    # Xử lý outliers
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
    df['YEARS_EMPLOYED'] = df['DAYS_EMPLOYED'] / -365  
    df['YEARS_EMPLOYED_GROUP'] = pd.cut(df['YEARS_EMPLOYED'], bins=[0, 1, 3, 5, 10, 100], labels=['<1', '1-3', '3-5', '5-10', '>10'])

    df['AGE'] = df['DAYS_BIRTH'] / -365  
    df['AGE_GROUP'] = pd.cut(df['AGE'], bins=[0, 30, 40, 50, 60, 100], labels=['20-30', '30-40', '40-50', '50-60', '>60'])

    # Tỉ lệ trẻ em trong gia đình
    df["CHILDREN_RATIO"] = df["CNT_CHILDREN"] / (df["CNT_FAM_MEMBERS"] + 1e-5)
    df["CHILDREN_GROUPED"] = df["CNT_CHILDREN"].clip(upper=3)
    df["FAM_MEMBERS_GROUPED"] = df["CNT_FAM_MEMBERS"].clip(upper=5)
    
    # Tổng hợp cờ địa chỉ
    addr_flags = [
        'REG_REGION_NOT_LIVE_REGION', 'REG_REGION_NOT_WORK_REGION',
        'LIVE_REGION_NOT_WORK_REGION', 'REG_CITY_NOT_LIVE_CITY',
        'REG_CITY_NOT_WORK_CITY', 'LIVE_CITY_NOT_WORK_CITY'
    ]
    df['TOTAL_ADDRESS_MISMATCH'] = df[addr_flags].sum(axis=1)

    # Tổng hợp tra cứu tín dụng
    bureau_cols = [c for c in df.columns if c.startswith('AMT_REQ_CREDIT_BUREAU_')]
    df['TOTAL_BUREAU_REQ'] = df[bureau_cols].sum(axis=1)
    
    # Đặc trưng về tài chính
    df['CREDIT_INCOME_PERCENT'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_INCOME_PERCENT'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    
    # Sửa lại định nghĩa thuật ngữ
    df['PAYMENT_RATE'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']  # Tỷ lệ trả / Vay
    df['CREDIT_TERM'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']   # Ước lượng thời hạn vay (tháng)
    
    df['DAYS_EMPLOYED_PERCENT'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    df['GOODS_PRICE_CREDIT_RATIO'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']

    # Nhóm điểm tín dụng từ bên thứ 3
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    
    # Dùng mean, min, max của pandas sẽ tự động bỏ qua các giá trị NaN
    df['EXT_SOURCE_MEAN'] = df[ext_cols].mean(axis=1)
    df['EXT_SOURCE_MIN']  = df[ext_cols].min(axis=1)
    df['EXT_SOURCE_MAX']  = df[ext_cols].max(axis=1)
    df['EXT_SOURCE_VAR']  = df[ext_cols].var(axis=1)  # Đo lường sự bất đồng giữa các tổ chức đánh giá
    df['EXT_SOURCE_PROD'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3'] # Khuếch đại tín hiệu
    # Biến tương tác chéo giữa các hệ số đánh giá quan trọng nhất
    df["EXT1_EXT2_INTERACTION"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"]
    df["EXT2_EXT3_INTERACTION"] = df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
    df["EXT_CREDIT_RATIO"] = df["EXT_SOURCE_MEAN"] * df["CREDIT_INCOME_PERCENT"]
    
    # 4. Nhóm tín hiệu hành vi
    # Cộng thêm 1e-5 ở mẫu số để tránh lỗi chia cho 0 
    df['SOCIAL_DEF_30_RATIO'] = df['DEF_30_CNT_SOCIAL_CIRCLE'] / (df['OBS_30_CNT_SOCIAL_CIRCLE'] + 1e-5)
    df['SOCIAL_DEF_60_RATIO'] = df['DEF_60_CNT_SOCIAL_CIRCLE'] / (df['OBS_60_CNT_SOCIAL_CIRCLE'] + 1e-5)

    return df

def aggregate_bureau(bureau_df):
    """
    Gộp dữ liệu từ bảng Bureau theo từng khách hàng SK_ID_CURR.
    Đã tích hợp các insight phân tích rủi ro từ EDA.
    """
    bureau_df = bureau_df.copy()
    
    # TẠO CÁC DOMAIN FEATURES TỪ INSIGHT EDA TRƯỚC KHI GROUPBY 
    # Hành vi trễ hạn trong quá khứ (HAS_OVERDUE)
    # Khách có từng bị quá hạn ngày nào hoặc có dư nợ quá hạn > 0 không?
    bureau_df['HAS_OVERDUE'] = ((bureau_df['CREDIT_DAY_OVERDUE'] > 0) | 
                                (bureau_df['AMT_CREDIT_SUM_OVERDUE'] > 0)).astype(int)
    
    # Mở khoản vay liên tục dưới 3 tháng
    # DAYS_CREDIT là số ngày âm, >= -90 tức là trong vòng 3 tháng đổ lại
    bureau_df['NEW_LOAN_UNDER_3M'] = (bureau_df['DAYS_CREDIT'] >= -90).astype(int)
    
    # Nợ xấu đang Active
    bureau_df['ACTIVE_AND_OVERDUE'] = ((bureau_df['CREDIT_ACTIVE'] == 'Active') & 
                                       (bureau_df['HAS_OVERDUE'] == 1)).astype(int)
    
    # Tỷ lệ nợ tồn đọng cao (Debt Ratio) trên từng khoản vay
    bureau_df['DEBT_RATIO'] = bureau_df['AMT_CREDIT_SUM_DEBT'] / (bureau_df['AMT_CREDIT_SUM'] + 1e-5)
    bureau_df['HIGH_DEBT_RATIO'] = (bureau_df['DEBT_RATIO'] > 0.8).astype(int)

    # THIẾT LẬP AGGREGATIONS
    num_aggregations = {
        'DAYS_CREDIT': ['min', 'max', 'mean', 'var'],
        'DAYS_CREDIT_ENDDATE': ['min', 'max', 'mean'],
        'DAYS_CREDIT_UPDATE': ['mean'],
        'CREDIT_DAY_OVERDUE': ['max', 'mean'],
        'AMT_CREDIT_MAX_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_DEBT': ['max', 'mean', 'sum'],
        'AMT_CREDIT_SUM_OVERDUE': ['mean'],
        'AMT_CREDIT_SUM_LIMIT': ['mean', 'sum'],
        'AMT_ANNUITY': ['max', 'mean'],
        'CNT_CREDIT_PROLONG': ['sum'],
        # Thêm các features vừa tạo vào pipeline tính toán:
        'HAS_OVERDUE': ['max', 'sum'], # max: có từng trễ ko? sum: có bao nhiêu khoản trễ?
        'NEW_LOAN_UNDER_3M': ['sum'], # sum: Mở bao nhiêu khoản trong 3 tháng qua?
        'ACTIVE_AND_OVERDUE': ['max', 'sum'], # max=1 -> Đang dính nợ xấu!
        'DEBT_RATIO': ['mean', 'max'], # Trung bình/Max tỷ lệ nợ
        'HIGH_DEBT_RATIO': ['sum'] # Số khoản vay đang mấp mé/vượt hạn mức (>80%)
    }
    
    # Các đặc trưng hạng mục (Categorical)
    cat_cols = bureau_df.select_dtypes(['object', 'category']).columns
    bureau_cat = pd.get_dummies(bureau_df[cat_cols], dummy_na=True)
    bureau_cat['SK_ID_CURR'] = bureau_df['SK_ID_CURR']
    
    cat_aggregations = {}
    for cat in bureau_cat.columns:
        if cat != 'SK_ID_CURR':
            cat_aggregations[cat] = ['mean']
            
    bureau_df_merged = pd.concat([
        bureau_df[['SK_ID_CURR'] + list(num_aggregations.keys())], 
        bureau_cat.drop(columns='SK_ID_CURR')
    ], axis=1)
    
    # Gom nhóm theo SK_ID_CURR
    bureau_agg = bureau_df_merged.groupby('SK_ID_CURR').agg({**num_aggregations, **cat_aggregations})
    bureau_agg.columns = pd.Index(['BUREAU_' + e[0] + "_" + e[1].upper() for e in bureau_agg.columns.tolist()])
    

    bureau_agg = bureau_agg.reset_index()
    
    # CÁC ĐẶC TRƯNG TỔNG HỢP SAU KHI ĐÃ GROUPBY
    # Tính đặc trưng bổ sung dựa vào CREDIT_ACTIVE
    active_agg = bureau_df[bureau_df['CREDIT_ACTIVE'] == 'Active'].groupby('SK_ID_CURR').size().reset_index(name='BUREAU_ACTIVE_COUNT')
    closed_agg = bureau_df[bureau_df['CREDIT_ACTIVE'] == 'Closed'].groupby('SK_ID_CURR').size().reset_index(name='BUREAU_CLOSED_COUNT')
    
    bureau_agg = bureau_agg.merge(active_agg, on='SK_ID_CURR', how='left')
    bureau_agg = bureau_agg.merge(closed_agg, on='SK_ID_CURR', how='left')
    
    # Tổng tỷ lệ nợ (Total Debt Ratio) cho toàn bộ các khoản vay của khách hàng
    bureau_agg['BUREAU_TOTAL_DEBT_RATIO'] = bureau_agg['BUREAU_AMT_CREDIT_SUM_DEBT_SUM'] / (bureau_agg['BUREAU_AMT_CREDIT_SUM_SUM'] + 1e-5)
    
    # Trám NaN cho những khách hàng không có Active/Closed
    bureau_agg['BUREAU_ACTIVE_COUNT'] = bureau_agg['BUREAU_ACTIVE_COUNT'].fillna(0)
    bureau_agg['BUREAU_CLOSED_COUNT'] = bureau_agg['BUREAU_CLOSED_COUNT'].fillna(0)
    
    return bureau_agg

def aggregate_installments(install_df):
    """
    Gộp dữ liệu từ bảng Installments Payments.
    Đã tối ưu tốc độ và tích hợp insight cờ đỏ từ EDA.
    """
    df = install_df.copy()
    
    # 1. INSIGHT: HÀNH VI TRẢ THIẾU (UNDERPAYMENT)
    df['PAYMENT_PERCENT'] = df['AMT_PAYMENT'] / (df['AMT_INSTALMENT'] + 1e-5)
    df['PAYMENT_DIFF'] = df['AMT_INSTALMENT'] - df['AMT_PAYMENT']
    # Tạo cờ đỏ: Có trả thiếu ở kỳ này không?
    df['IS_UNDERPAID'] = (df['PAYMENT_DIFF'] > 0).astype(int)
    
    # 2. INSIGHT: HÀNH VI TRẢ TRỄ (LATE PAYMENT)
    df['DPD'] = df['DAYS_ENTRY_PAYMENT'] - df['DAYS_INSTALMENT']
    # Dùng clip(lower=0) chạy nhanh hơn so với apply lambda
    df['DPD'] = df['DPD'].clip(lower=0)
    # Tạo cờ đỏ: Có trả trễ hạn không?
    df['IS_LATE'] = (df['DPD'] > 0).astype(int)
    
    df['DBD'] = df['DAYS_INSTALMENT'] - df['DAYS_ENTRY_PAYMENT']
    df['DBD'] = df['DBD'].clip(lower=0)
    
    # 3. TRÍCH XUẤT ĐẶC TRƯNG
    aggregations = {
        'NUM_INSTALMENT_VERSION': ['nunique'],
        'DPD': ['max', 'mean', 'sum'],
        'DBD': ['max', 'mean', 'sum'],
        'PAYMENT_PERCENT': ['max', 'mean', 'var'],
        'PAYMENT_DIFF': ['max', 'mean', 'sum', 'var'],
        'AMT_INSTALMENT': ['max', 'mean', 'sum'],
        'AMT_PAYMENT': ['min', 'max', 'mean', 'sum'],
        
        # Bắt trực tiếp tín hiệu rủi ro từ EDA:
        'IS_UNDERPAID': ['mean', 'sum'], # mean = Tỷ lệ số kỳ trả thiếu
        'IS_LATE': ['mean', 'sum'],      # mean = Tỷ lệ số kỳ bị trễ hạn
        
        # Thâm niên khách hàng ("Khách hàng cũ")
        'DAYS_INSTALMENT': ['min', 'max'] 
    }
    
    install_agg = df.groupby('SK_ID_CURR').agg(aggregations)
    install_agg.columns = pd.Index(['INSTAL_' + e[0] + "_" + e[1].upper() for e in install_agg.columns.tolist()])
    
    # Tổng số khoản thanh toán
    install_agg['INSTAL_COUNT'] = df.groupby('SK_ID_CURR').size()
    
    # Đưa SK_ID_CURR trở lại thành column để dễ merge
    return install_agg.reset_index()


def build_merged_dataset(app_df, bureau_df, install_df):
    """
    Pipeline chính để gộp tất cả.
    Sử dụng merge an toàn thay cho join.
    """
    print('Processing Application features...')
    app_fe = create_app_features(app_df)
    
    print('Processing Bureau aggregations...')
    bureau_agg = aggregate_bureau(bureau_df)
    
    print('Processing Installments aggregations...')
    install_agg = aggregate_installments(install_df)
    
    print('Merging all together...')
    # Sử dụng merge với how='left' giúp pipeline ổn định hơn bất chấp trạng thái của index
    app_merged = app_fe.merge(bureau_agg, on='SK_ID_CURR', how='left')
    app_merged = app_merged.merge(install_agg, on='SK_ID_CURR', how='left')
    
    return app_merged