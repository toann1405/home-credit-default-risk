import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


def create_app_features(df, version="v2"):
    """
    Tạo các features bổ sung (Domain features) cho bảng application.

    version="v1": đúng bộ đặc trưng cũ (để làm ablation so sánh công bằng).
    version="v2": thêm CREDIT_DOWNPAYMENT (xem cuối hàm).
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

    if version == "v2":
        # Khoản "tự trả trước": giá hàng hoá trừ số tiền vay. Ý tưởng lấy từ writeup hạng 1
        # cuộc thi Home Credit (credit_downpayment). Người tự bỏ tiền nhiều thường ít rủi ro hơn.
        # Lưu ý: credit/annuity và credit/goods_price trong writeup TRÙNG với CREDIT_TERM và
        # nghịch đảo của GOODS_PRICE_CREDIT_RATIO đã có, nên không thêm lại (tránh cột trùng
        # làm "chia" importance giữa các bản sao).
        df['CREDIT_DOWNPAYMENT'] = df['AMT_GOODS_PRICE'] - df['AMT_CREDIT']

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

def aggregate_installments(install_df, version="v2"):
    """
    Gộp dữ liệu từ bảng Installments Payments.
    Đã tối ưu tốc độ và tích hợp insight cờ đỏ từ EDA.

    version="v2" thêm đặc trưng theo cửa sổ thời gian (xem _installment_window_features).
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
    
    install_agg = install_agg.reset_index()

    if version == "v2":
        window_agg = _installment_window_features(df)
        install_agg = install_agg.merge(window_agg, on='SK_ID_CURR', how='left')

    # Trả về SK_ID_CURR dạng cột để dễ merge
    return install_agg


def _installment_window_features(df):
    """
    Hành vi trả nợ GẦN ĐÂY thường dự báo tốt hơn trung bình cả đời.
    Ví dụ: một người từng trễ hạn 5 năm trước nhưng 1 năm nay trả đều khác hẳn
    người vừa trễ liên tục 3 tháng gần đây. Vì vậy ta tính lại vài chỉ số
    trên các cửa sổ 365/180/90 ngày và trên N kỳ trả gần nhất.

    DAYS_INSTALMENT là số ngày (âm) so với ngày nộp hồ sơ hiện tại, nên
    DAYS_INSTALMENT >= -W nghĩa là "trong W ngày trước khi nộp hồ sơ".
    Không dùng TARGET => không rò rỉ nhãn.
    """
    window_aggs = {
        'DPD': ['max', 'mean'],
        'IS_LATE': ['mean'],
        'IS_UNDERPAID': ['mean'],
        'PAYMENT_DIFF': ['sum'],
        'AMT_INSTALMENT': ['count'],  # số kỳ trong cửa sổ
    }
    parts = []
    for days in (365, 180, 90):
        recent = df[df['DAYS_INSTALMENT'] >= -days]
        agg = recent.groupby('SK_ID_CURR').agg(window_aggs)
        agg.columns = [f'INSTAL_L{days}D_{c}_{f.upper()}' for c, f in agg.columns]
        parts.append(agg)

    # N kỳ gần nhất: sắp xếp theo thời điểm đến hạn, mới nhất lên đầu rồi lấy head(N)
    ordered = df.sort_values(['SK_ID_CURR', 'DAYS_INSTALMENT'], ascending=[True, False])
    for n in (5, 20):
        last_n = ordered.groupby('SK_ID_CURR').head(n)
        agg = last_n.groupby('SK_ID_CURR').agg({'DPD': ['mean'], 'IS_LATE': ['mean']})
        agg.columns = [f'INSTAL_LAST{n}_{c}_{f.upper()}' for c, f in agg.columns]
        parts.append(agg)

    return pd.concat(parts, axis=1).reset_index()


# 365243 là "giá trị giữ chỗ" (≈1000 năm) của Home Credit cho ngày chưa xảy ra -> coi là thiếu.
DAYS_SENTINEL = 365243


def _safe_div(a, b):
    """Chia an toàn: mẫu số = 0 thì trả NaN thay vì inf (inf làm hỏng LogReg/MLP)."""
    return a / b.replace(0, np.nan)


def aggregate_previous(prev_df):
    """
    Gộp bảng previous_application (các hồ sơ vay TRƯỚC ĐÂY tại chính Home Credit)
    lên cấp khách hàng SK_ID_CURR.

    Ý tưởng nghiệp vụ:
    - Bị từ chối nhiều lần => tổ chức đã từng đánh giá người này rủi ro.
    - Xin nhiều hơn được duyệt (APP_CREDIT_RATIO > 1) => bị cắt hạn mức.
    - Lãi suất ngầm định cao (SIMPLE_INTEREST) => thuộc nhóm giá rủi ro cao.
    - Các hồ sơ GẦN ĐÂY nhất phản ánh tình hình hiện tại tốt hơn hồ sơ cũ.
    """
    prev = prev_df.copy()

    for col in ['DAYS_FIRST_DRAWING', 'DAYS_FIRST_DUE', 'DAYS_LAST_DUE_1ST_VERSION',
                'DAYS_LAST_DUE', 'DAYS_TERMINATION']:
        prev[col] = prev[col].replace(DAYS_SENTINEL, np.nan)

    prev['APP_CREDIT_RATIO'] = _safe_div(prev['AMT_APPLICATION'], prev['AMT_CREDIT'])
    prev['PREV_CREDIT_DOWNPAYMENT'] = prev['AMT_GOODS_PRICE'] - prev['AMT_CREDIT']
    # Lãi đơn ước lượng: tổng phải trả (kỳ trả * số kỳ) so với số tiền vay
    prev['SIMPLE_INTEREST'] = _safe_div(prev['AMT_ANNUITY'] * prev['CNT_PAYMENT'] - prev['AMT_CREDIT'],
                                        prev['AMT_CREDIT'])
    prev['IS_APPROVED'] = (prev['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
    prev['IS_REFUSED'] = (prev['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)
    # Khoản đã duyệt mà chưa tới hạn cuối (DAYS_LAST_DUE trống hoặc ở tương lai) = còn đang trả
    is_active = (prev['IS_APPROVED'] == 1) & (prev['DAYS_LAST_DUE'].isna() | (prev['DAYS_LAST_DUE'] > 0))
    prev['ACTIVE_ANNUITY'] = np.where(is_active, prev['AMT_ANNUITY'], 0.0)

    num_aggs = {
        'AMT_ANNUITY': ['mean', 'max'],
        'AMT_APPLICATION': ['mean', 'max'],
        'AMT_CREDIT': ['mean', 'max', 'sum'],
        'AMT_DOWN_PAYMENT': ['mean', 'max'],
        'AMT_GOODS_PRICE': ['mean', 'max'],
        'APP_CREDIT_RATIO': ['mean', 'min', 'max'],
        'PREV_CREDIT_DOWNPAYMENT': ['mean'],
        'SIMPLE_INTEREST': ['mean', 'max'],
        'CNT_PAYMENT': ['mean', 'sum'],
        'DAYS_DECISION': ['min', 'max', 'mean'],
        'RATE_DOWN_PAYMENT': ['mean', 'max'],
        'ACTIVE_ANNUITY': ['sum'],
    }
    agg = prev.groupby('SK_ID_CURR').agg(num_aggs)
    agg.columns = [f'PREV_{c}_{f.upper()}' for c, f in agg.columns]

    grp = prev.groupby('SK_ID_CURR')
    agg['PREV_COUNT'] = grp.size()
    agg['PREV_APPROVED_COUNT'] = grp['IS_APPROVED'].sum()
    agg['PREV_REFUSED_COUNT'] = grp['IS_REFUSED'].sum()
    agg['PREV_REFUSED_RATE'] = agg['PREV_REFUSED_COUNT'] / agg['PREV_COUNT']

    # Hồ sơ gần nhất có DAYS_DECISION lớn nhất (gần 0 nhất) -> sắp xếp giảm dần
    ordered = prev.sort_values(['SK_ID_CURR', 'DAYS_DECISION'], ascending=[True, False])
    for n in (3, 5):
        last_n = ordered.groupby('SK_ID_CURR').head(n)
        last_agg = last_n.groupby('SK_ID_CURR').agg({
            'AMT_CREDIT': 'mean', 'AMT_ANNUITY': 'mean', 'CNT_PAYMENT': 'mean',
            'APP_CREDIT_RATIO': 'mean', 'SIMPLE_INTEREST': 'mean', 'IS_REFUSED': 'mean',
        })
        last_agg.columns = [f'PREV_LAST{n}_{c}_MEAN' for c in last_agg.columns]
        agg = agg.join(last_agg)

    # Thông tin dạng hạng mục của hồ sơ gần nhất: giữ kiểu category để
    # LightGBM/XGBoost xử lý trực tiếp, LogReg/MLP sẽ one-hot trong Pipeline.
    last = ordered.groupby('SK_ID_CURR').head(1).set_index('SK_ID_CURR')
    agg['PREV_LAST_PRODUCT_COMBINATION'] = last['PRODUCT_COMBINATION'].astype('category')
    agg['PREV_LAST_CONTRACT_STATUS'] = last['NAME_CONTRACT_STATUS'].astype('category')
    agg['PREV_LAST_YIELD_GROUP'] = last['NAME_YIELD_GROUP'].astype('category')
    agg['PREV_LAST_DAYS_DECISION'] = last['DAYS_DECISION']

    return agg.reset_index()


def aggregate_pos_cash(pos_df):
    """
    Gộp bảng POS_CASH_balance (số dư hằng THÁNG của các khoản vay POS/tiền mặt trước đây).

    Ý tưởng: số ngày quá hạn (SK_DPD), tỉ lệ tháng bị quá hạn, và còn bao nhiêu kỳ
    phải trả (gánh nặng hiện tại). Cửa sổ 12 tháng gần nhất bắt hành vi mới.
    MONTHS_BALANCE là số tháng (âm) so với ngày nộp hồ sơ hiện tại.
    """
    pos = pos_df.copy()
    pos['DPD_POSITIVE'] = (pos['SK_DPD'] > 0).astype(int)

    agg = pos.groupby('SK_ID_CURR').agg({
        'MONTHS_BALANCE': ['min', 'max', 'size'],
        'SK_DPD': ['max', 'mean'],
        'SK_DPD_DEF': ['max', 'mean'],
        'DPD_POSITIVE': ['mean'],
        'SK_ID_PREV': ['nunique'],
    })
    agg.columns = [f'POS_{c}_{f.upper()}' for c, f in agg.columns]
    agg = agg.rename(columns={'POS_MONTHS_BALANCE_SIZE': 'POS_COUNT_MONTHS',
                              'POS_SK_ID_PREV_NUNIQUE': 'POS_N_PREV',
                              'POS_DPD_POSITIVE_MEAN': 'POS_DPD_POSITIVE_RATE'})

    # Dòng MỚI NHẤT của mỗi khoản vay cũ: còn lại bao nhiêu kỳ?
    latest = (pos.sort_values(['SK_ID_PREV', 'MONTHS_BALANCE'], ascending=[True, False])
                 .groupby('SK_ID_PREV').head(1).copy())
    latest['REMAINING_RATIO'] = _safe_div(latest['CNT_INSTALMENT_FUTURE'], latest['CNT_INSTALMENT'])
    latest_agg = latest.groupby('SK_ID_CURR').agg({
        'CNT_INSTALMENT_FUTURE': ['mean', 'sum'],
        'REMAINING_RATIO': ['mean'],
    })
    latest_agg.columns = [f'POS_LATEST_{c}_{f.upper()}' for c, f in latest_agg.columns]
    agg = agg.join(latest_agg)

    # Số khoản vay cũ đã tất toán (có ít nhất 1 tháng trạng thái Completed)
    completed = pos[pos['NAME_CONTRACT_STATUS'] == 'Completed']
    agg['POS_COMPLETED_COUNT'] = completed.groupby('SK_ID_CURR')['SK_ID_PREV'].nunique()
    agg['POS_COMPLETED_COUNT'] = agg['POS_COMPLETED_COUNT'].fillna(0)

    recent = pos[pos['MONTHS_BALANCE'] >= -12]
    recent_agg = recent.groupby('SK_ID_CURR').agg({'SK_DPD': ['max', 'mean']})
    recent_agg.columns = [f'POS_L12M_{c}_{f.upper()}' for c, f in recent_agg.columns]
    agg = agg.join(recent_agg)

    return agg.reset_index()


def merge_features(app_df, agg_tables, version="v2"):
    """
    Ghép đặc trưng application với các bảng đã aggregate (left join theo SK_ID_CURR).

    Vì sao tách "aggregate" và "merge"?
    Bản cũ aggregate lại toàn bộ bureau/installments 2 lần (train rồi test). Kết quả
    giống nhau vì aggregate theo từng SK_ID_CURR (không học tham số nào trên dữ liệu),
    nên chỉ cần tính 1 lần rồi ghép cho cả train và test — nhanh hơn, ít RAM hơn.
    Left join giữ nguyên số dòng; khách không có lịch sử sẽ nhận NaN.
    """
    merged = create_app_features(app_df, version=version)
    for table in agg_tables:
        merged = merged.merge(table, on='SK_ID_CURR', how='left')
    return merged


def build_merged_dataset(app_df, bureau_df, install_df):
    """
    Giữ lại API cũ (v1) để notebook cũ vẫn chạy: application + bureau + installments.
    """
    print('Processing Application features...')
    app_fe = create_app_features(app_df, version="v1")

    print('Processing Bureau aggregations...')
    bureau_agg = aggregate_bureau(bureau_df)

    print('Processing Installments aggregations...')
    install_agg = aggregate_installments(install_df, version="v1")

    print('Merging all together...')
    app_merged = app_fe.merge(bureau_agg, on='SK_ID_CURR', how='left')
    app_merged = app_merged.merge(install_agg, on='SK_ID_CURR', how='left')
    return app_merged
