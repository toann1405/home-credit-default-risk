"""
Demo chấm điểm tín dụng (Streamlit).

Chạy:  streamlit run app/streamlit_app.py
Cần chạy trước: src.train -> notebook 06 (scoring_config, calibrator) -> notebook 07 (mẫu, background).

Luồng: chọn một khách trong holdout (mô hình chưa từng thấy) -> có thể sửa vài trường
của hồ sơ -> tính lại đặc trưng application -> LightGBM -> hiệu chỉnh xác suất (isotonic)
-> PD -> điểm 300–850 (MÔ PHỎNG, không phải FICO) -> nhóm quyết định -> SHAP waterfall.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # để import src/
from src import config                                          # noqa: E402
from src.build_features import create_app_features              # noqa: E402
from src.pipelines import to_category                           # noqa: E402
from src.scoring import decision_band, pd_to_score              # noqa: E402

ART = config.artifacts_dir('v2')

# Các trường cho phép sửa: (cột gốc, nhãn, kiểu)
EDITABLE = [
    ('AMT_INCOME_TOTAL', 'Thu nhập năm', 'money'),
    ('AMT_CREDIT', 'Số tiền vay', 'money'),
    ('AMT_ANNUITY', 'Số tiền trả mỗi kỳ', 'money'),
    ('AMT_GOODS_PRICE', 'Giá hàng hoá', 'money'),
    ('EXT_SOURCE_1', 'Điểm bên ngoài 1', 'score'),
    ('EXT_SOURCE_2', 'Điểm bên ngoài 2', 'score'),
    ('EXT_SOURCE_3', 'Điểm bên ngoài 3', 'score'),
]


@st.cache_resource
def load_artifacts():
    try:
        pipe = joblib.load(ART / 'models' / 'lgbm.joblib')
    except ModuleNotFoundError as exc:
        # Thường xảy ra khi chạy streamlit từ Anaconda base (không có lightgbm),
        # không liên quan đến việc chuyển repo sang ổ D.
        st.error(
            'Không import được LightGBM. App phải chạy bằng env **home-credit**, ví dụ: '
            'conda activate home-credit rồi python -m streamlit run app/streamlit_app.py '
            '(đừng dùng streamlit trên PATH nếu nó trỏ tới Anaconda base). '
            'Lỗi này không phải do chuyển thư mục repo sang ổ D.'
        )
        st.exception(exc)
        st.stop()
    calibrator = joblib.load(ART / 'models' / 'calibrator_isotonic.joblib')
    cfg = json.loads((ART / 'scoring_config.json').read_text(encoding='utf-8'))
    features = json.loads((ART / 'feature_names.json').read_text())
    raw = pd.read_parquet(ART / 'app_samples_raw.parquet').set_index(config.ID_COL)
    feats = pd.read_parquet(ART / 'app_samples_features.parquet').set_index(config.ID_COL)
    explainer = shap.TreeExplainer(pipe.named_steps['model'])
    return pipe, calibrator, cfg, features, raw, feats, explainer


def build_row(raw_row: pd.Series, feat_row: pd.Series, features: list) -> pd.DataFrame:
    """
    Tính lại các đặc trưng application từ hồ sơ (đã sửa), giữ nguyên các đặc trưng
    lịch sử (bureau, previous, POS, installments) vì người dùng không sửa lịch sử.
    """
    app_fe = create_app_features(raw_row.to_frame().T.reset_index(names=config.ID_COL), version='v2')
    row = feat_row.to_frame().T.copy()
    for col in app_fe.columns:
        if col in row.columns and col != config.ID_COL:
            row[col] = app_fe[col].to_numpy()
    return to_category(row[features].infer_objects())


def main():
    st.set_page_config(page_title='Chấm điểm tín dụng – Home Credit', layout='wide')
    st.title('Chấm điểm rủi ro tín dụng (demo)')
    st.caption('Điểm 300–850 là thang **mô phỏng** kiểu scorecard, không phải điểm FICO. '
               'Mô hình: LightGBM; khách hàng lấy từ tập holdout (mô hình chưa từng thấy).')

    pipe, calibrator, cfg, features, raw, feats, explainer = load_artifacts()

    with st.sidebar:
        sk_id = st.selectbox('Chọn SK_ID_CURR (holdout)', raw.index.tolist())
        raw_row = raw.loc[sk_id].copy()
        st.markdown('**Sửa hồ sơ** (để trống = giữ nguyên)')
        for col, label, kind in EDITABLE:
            current = raw_row[col]
            if kind == 'money':
                val = st.number_input(label, min_value=0.0,
                                      value=float(current) if pd.notna(current) else 0.0, step=1000.0)
            else:
                val = st.slider(label, 0.0, 1.0, float(current) if pd.notna(current) else 0.5, 0.01,
                                help='Giá trị gốc bị thiếu' if pd.isna(current) else None)
                if pd.isna(current) and not st.checkbox(f'Dùng giá trị cho {col}', key=col):
                    val = np.nan
            raw_row[col] = val
        age = st.slider('Tuổi', 18, 75, int(-raw.loc[sk_id, 'DAYS_BIRTH'] / 365))
        raw_row['DAYS_BIRTH'] = -age * 365

    X = build_row(raw_row, feats.loc[sk_id], features)
    model_score = float(pipe.predict_proba(X)[:, 1][0])
    pd_value = float(calibrator.predict([model_score])[0])
    score = float(pd_to_score(pd_value, **cfg['scorecard']))
    band = decision_band(pd_value, cfg['reject_pd'], cfg['review_pd'])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('PD (đã hiệu chỉnh)', f'{pd_value:.1%}')
    c2.metric('Điểm mô phỏng', f'{score:.0f}')
    c3.metric('Quyết định', band)
    c4.metric('Nhãn thật (holdout)', 'Vỡ nợ' if feats.loc[sk_id, config.TARGET] == 1 else 'Trả đúng hạn')
    st.caption(f"Ngưỡng: từ chối nếu PD ≥ {cfg['reject_pd']:.1%}, xem xét nếu PD ≥ {cfg['review_pd']:.1%} "
               f"(giả định chi phí FN:FP = {cfg['cost_assumption']['fn_reject']:.0f}:1 và "
               f"{cfg['cost_assumption']['fn_review']:.0f}:1).")

    st.subheader('Vì sao mô hình cho điểm này? (SHAP)')
    Xt = pipe[:-1].transform(X)
    sv = explainer(Xt)
    if sv.values.ndim == 3:
        sv = sv[:, :, 1]
    fig = plt.figure()
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    st.pyplot(fig, clear_figure=True)
    st.caption('Thanh đỏ đẩy rủi ro lên, thanh xanh kéo rủi ro xuống (thang log-odds của mô hình, '
               'trước hiệu chỉnh). SHAP mô tả mô hình, không phải quan hệ nhân quả.')


if __name__ == '__main__':
    main()
