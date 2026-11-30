"""
Demo chấm điểm tín dụng (Streamlit).

Chạy:  python -m streamlit run app/streamlit_app.py
Cần chạy trước: src.train -> notebook 06 (scoring_config, calibrator) -> notebook 07
(mẫu, background) -> python -m src.app_input (app_defaults.json).

Hai chế độ:
- Khách holdout (what-if): chọn SK_ID_CURR, sửa vài trường, giữ lịch sử tín dụng.
- Hồ sơ mới: form đơn vay, các trường khác = trung vị/mode train, lịch sử = NaN
  (khách thin-file).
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
from src.app_input import build_new_applicant_features, load_defaults  # noqa: E402
from src.build_features import create_app_features              # noqa: E402
from src.pipelines import to_category                           # noqa: E402
from src.scoring import decision_band, pd_to_score              # noqa: E402

# #region agent log
import inspect as _inspect
import json as _json
import time as _time
try:
    _fn = getattr(config, "artifacts_dir", None)
    _code = getattr(_fn, "__code__", None)
    _payload = {
        "sessionId": "d444c1",
        "runId": "pre-fix",
        "hypothesisId": "A",
        "location": "app/streamlit_app.py:ART",
        "message": "inspect artifacts_dir before call",
        "data": {
            "config_file": getattr(config, "__file__", None),
            "config_module": getattr(config, "__name__", None),
            "config_type": type(config).__name__,
            "fn_repr": repr(_fn),
            "signature": str(_inspect.signature(_fn)) if _fn else None,
            "co_varnames": list(_code.co_varnames) if _code else None,
            "co_argcount": _code.co_argcount if _code else None,
            "sys_path0": sys.path[0] if sys.path else None,
        },
        "timestamp": int(_time.time() * 1000),
    }
    with open(r"d:\STUDY\DM\BTL\home-credit-default-risk\.cursor\debug-d444c1.log", "a", encoding="utf-8") as _df:
        _df.write(_json.dumps(_payload) + "\n")
except Exception as _e:
    with open(r"d:\STUDY\DM\BTL\home-credit-default-risk\.cursor\debug-d444c1.log", "a", encoding="utf-8") as _df:
        _df.write(_json.dumps({"sessionId": "d444c1", "runId": "pre-fix", "hypothesisId": "B", "location": "app/streamlit_app.py:ART", "message": "inspect failed", "data": {"err": repr(_e)}, "timestamp": int(_time.time() * 1000)}) + "\n")
# #endregion

try:
    ART = config.artifacts_dir()
except TypeError as _te:
    # #region agent log
    try:
        with open(r"d:\STUDY\DM\BTL\home-credit-default-risk\.cursor\debug-d444c1.log", "a", encoding="utf-8") as _df:
            _df.write(_json.dumps({"sessionId": "d444c1", "runId": "pre-fix", "hypothesisId": "A", "location": "app/streamlit_app.py:ART.call", "message": "artifacts_dir TypeError", "data": {"err": repr(_te)}, "timestamp": int(_time.time() * 1000)}) + "\n")
    except Exception:
        pass
    # #endregion
    raise


EDITABLE = [
    ('AMT_INCOME_TOTAL', 'Thu nhập năm', 'money'),
    ('AMT_CREDIT', 'Số tiền vay', 'money'),
    ('AMT_ANNUITY', 'Số tiền trả mỗi kỳ', 'money'),
    ('AMT_GOODS_PRICE', 'Giá hàng hoá', 'money'),
    ('EXT_SOURCE_1', 'Điểm bên ngoài 1', 'score'),
    ('EXT_SOURCE_2', 'Điểm bên ngoài 2', 'score'),
    ('EXT_SOURCE_3', 'Điểm bên ngoài 3', 'score'),
]

MODE_HOLDOUT = 'Khách holdout (what-if)'
MODE_NEW = 'Hồ sơ mới'


@st.cache_resource
def load_artifacts():
    try:
        pipe = joblib.load(ART / 'models' / 'lgbm.joblib')
    except ModuleNotFoundError as exc:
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
    defaults = load_defaults()
    return pipe, calibrator, cfg, features, raw, feats, explainer, defaults


def build_row(raw_row: pd.Series, feat_row: pd.Series, features: list) -> pd.DataFrame:
    """Tính lại đặc trưng application từ hồ sơ đã sửa, giữ nguyên lịch sử."""
    app_fe = create_app_features(raw_row.to_frame().T.reset_index(names=config.ID_COL))
    row = feat_row.to_frame().T.copy()
    for col in app_fe.columns:
        if col in row.columns and col != config.ID_COL:
            row[col] = app_fe[col].to_numpy()
    return to_category(row[features].infer_objects())


def _choice(defaults: dict, col: str, fallback: list) -> list:
    opts = defaults.get('choices', {}).get(col) or fallback
    return [str(x) for x in opts]


def _default_num(defaults: dict, col: str, fallback: float) -> float:
    v = defaults.get('values', {}).get(col)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return fallback
    return float(v)


def sidebar_new_form(defaults: dict) -> dict:
    """Form hồ sơ mới. Trả về overrides cho build_new_applicant_features()."""
    st.markdown('**Nhập hồ sơ mới** (các trường khác = trung vị/mode trên tập train)')
    income = st.number_input(
        'Thu nhập năm', min_value=0.0,
        value=_default_num(defaults, 'AMT_INCOME_TOTAL', 150000.0), step=1000.0)
    credit = st.number_input(
        'Số tiền vay', min_value=0.0,
        value=_default_num(defaults, 'AMT_CREDIT', 500000.0), step=1000.0)
    annuity = st.number_input(
        'Số tiền trả mỗi kỳ', min_value=0.0,
        value=_default_num(defaults, 'AMT_ANNUITY', 25000.0), step=500.0)
    goods = st.number_input(
        'Giá hàng hoá', min_value=0.0,
        value=_default_num(defaults, 'AMT_GOODS_PRICE', 450000.0), step=1000.0)

    days_birth = defaults.get('values', {}).get('DAYS_BIRTH', -40 * 365)
    age_default = int(max(18, min(75, round(-float(days_birth) / 365)))) if days_birth is not None else 40
    age = st.slider('Tuổi', 18, 75, age_default)

    days_emp = defaults.get('values', {}).get('DAYS_EMPLOYED')
    # Sentinel 365243 hoặc giá trị dương lạ -> coi như không có số năm làm việc.
    if days_emp is None or float(days_emp) > 0:
        years_default = 0.0
    else:
        years_default = float(min(50.0, max(0.0, -float(days_emp) / 365)))
    years_emp = st.number_input('Số năm làm việc', min_value=0.0, max_value=50.0,
                                value=round(years_default, 1), step=0.5)

    gender_opts = _choice(defaults, 'CODE_GENDER', ['F', 'M'])
    gender = st.selectbox('Giới tính', gender_opts,
                          index=gender_opts.index(str(defaults['values'].get('CODE_GENDER', 'F')))
                          if str(defaults['values'].get('CODE_GENDER', 'F')) in gender_opts else 0)
    fam_opts = _choice(defaults, 'NAME_FAMILY_STATUS', ['Married'])
    fam = st.selectbox('Tình trạng gia đình', fam_opts,
                       index=fam_opts.index(str(defaults['values'].get('NAME_FAMILY_STATUS')))
                       if str(defaults['values'].get('NAME_FAMILY_STATUS')) in fam_opts else 0)
    edu_opts = _choice(defaults, 'NAME_EDUCATION_TYPE', ['Secondary / secondary special'])
    edu = st.selectbox('Học vấn', edu_opts,
                       index=edu_opts.index(str(defaults['values'].get('NAME_EDUCATION_TYPE')))
                       if str(defaults['values'].get('NAME_EDUCATION_TYPE')) in edu_opts else 0)
    inc_opts = _choice(defaults, 'NAME_INCOME_TYPE', ['Working'])
    inc_type = st.selectbox('Loại thu nhập', inc_opts,
                            index=inc_opts.index(str(defaults['values'].get('NAME_INCOME_TYPE')))
                            if str(defaults['values'].get('NAME_INCOME_TYPE')) in inc_opts else 0)
    children = st.number_input('Số con', min_value=0, max_value=19,
                               value=int(_default_num(defaults, 'CNT_CHILDREN', 0)), step=1)
    car = st.selectbox('Có xe', ['Y', 'N'],
                       index=0 if defaults['values'].get('FLAG_OWN_CAR') == 'Y' else 1)
    realty = st.selectbox('Có nhà', ['Y', 'N'],
                          index=0 if defaults['values'].get('FLAG_OWN_REALTY') == 'Y' else 1)

    st.markdown('**Điểm tín dụng bên ngoài** (bỏ chọn nếu không có)')
    ext = {}
    for col, label in [('EXT_SOURCE_1', 'Điểm bên ngoài 1'),
                       ('EXT_SOURCE_2', 'Điểm bên ngoài 2'),
                       ('EXT_SOURCE_3', 'Điểm bên ngoài 3')]:
        has = st.checkbox(f'Có {label}', value=False, key=f'new_{col}_has')
        if has:
            ext[col] = st.slider(label, 0.0, 1.0, 0.5, 0.01, key=f'new_{col}')
        else:
            ext[col] = None

    return {
        'AMT_INCOME_TOTAL': income,
        'AMT_CREDIT': credit,
        'AMT_ANNUITY': annuity,
        'AMT_GOODS_PRICE': goods,
        'AGE': age,
        'YEARS_EMPLOYED': years_emp,
        'CODE_GENDER': gender,
        'NAME_FAMILY_STATUS': fam,
        'NAME_EDUCATION_TYPE': edu,
        'NAME_INCOME_TYPE': inc_type,
        'CNT_CHILDREN': int(children),
        'FLAG_OWN_CAR': car,
        'FLAG_OWN_REALTY': realty,
        **ext,
    }


def score_and_show(pipe, calibrator, cfg, explainer, X, true_label=None, thin_file=False):
    model_score = float(pipe.predict_proba(X)[:, 1][0])
    pd_value = float(calibrator.predict([model_score])[0])
    score = float(pd_to_score(pd_value, **cfg['scorecard']))
    band = decision_band(pd_value, cfg['reject_pd'], cfg['review_pd'])

    cols = st.columns(3 if true_label is None else 4)
    cols[0].metric('PD (đã hiệu chỉnh)', f'{pd_value:.1%}')
    cols[1].metric('Điểm mô phỏng', f'{score:.0f}')
    cols[2].metric('Quyết định', band)
    if true_label is not None:
        cols[3].metric('Nhãn thật (holdout)',
                       'Vỡ nợ' if true_label == 1 else 'Trả đúng hạn')
    st.caption(
        f"Ngưỡng: từ chối nếu PD ≥ {cfg['reject_pd']:.1%}, "
        f"xem xét nếu PD ≥ {cfg['review_pd']:.1%} "
        f"(giả định chi phí FN:FP = {cfg['cost_assumption']['fn_reject']:.0f}:1 và "
        f"{cfg['cost_assumption']['fn_review']:.0f}:1)."
    )
    if thin_file:
        st.info(
            'Hồ sơ mới được chấm ở dạng **thin-file**: toàn bộ đặc trưng lịch sử '
            '(`BUREAU_*`, `PREV_*`, `POS_*`, `INSTAL_*`) để trống (NaN). '
            'Kết quả phản ánh khách chưa có (hoặc không cung cấp) lịch sử tín dụng '
            'tại bureau / khoản vay cũ. Các trường đơn vay không nhập được điền '
            'bằng trung vị hoặc mode trên tập train (không dùng holdout).'
        )

    st.subheader('Vì sao mô hình cho điểm này? (SHAP)')
    Xt = pipe[:-1].transform(X)
    sv = explainer(Xt)
    if sv.values.ndim == 3:
        sv = sv[:, :, 1]
    fig = plt.figure()
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    st.pyplot(fig, clear_figure=True)
    st.caption(
        'Thanh đỏ đẩy rủi ro lên, thanh xanh kéo rủi ro xuống (thang log-odds của mô hình, '
        'trước hiệu chỉnh). SHAP mô tả mô hình, không phải quan hệ nhân quả.'
    )
    return pd_value, score, band


def main():
    st.set_page_config(page_title='Chấm điểm tín dụng – Home Credit', layout='wide')
    st.title('Chấm điểm rủi ro tín dụng (demo)')
    st.caption(
        'Điểm 300–850 là thang **mô phỏng** kiểu scorecard, không phải điểm FICO. '
        'Mô hình: LightGBM. Có hai chế độ: khách holdout (mô hình chưa từng thấy, '
        'có thể sửa hồ sơ) hoặc nhập một hồ sơ mới (thin-file).'
    )

    pipe, calibrator, cfg, features, raw, feats, explainer, defaults = load_artifacts()

    with st.sidebar:
        mode = st.radio('Chế độ', [MODE_HOLDOUT, MODE_NEW])
        if mode == MODE_HOLDOUT:
            sk_id = st.selectbox('Chọn SK_ID_CURR (holdout)', raw.index.tolist())
            raw_row = raw.loc[sk_id].copy()
            st.markdown('**Sửa hồ sơ** (để trống = giữ nguyên)')
            for col, label, kind in EDITABLE:
                current = raw_row[col]
                if kind == 'money':
                    val = st.number_input(
                        label, min_value=0.0,
                        value=float(current) if pd.notna(current) else 0.0, step=1000.0)
                else:
                    val = st.slider(
                        label, 0.0, 1.0,
                        float(current) if pd.notna(current) else 0.5, 0.01,
                        help='Giá trị gốc bị thiếu' if pd.isna(current) else None)
                    if pd.isna(current) and not st.checkbox(f'Dùng giá trị cho {col}', key=col):
                        val = np.nan
                raw_row[col] = val
            age = st.slider('Tuổi', 18, 75, int(-raw.loc[sk_id, 'DAYS_BIRTH'] / 365))
            raw_row['DAYS_BIRTH'] = -age * 365
            X = build_row(raw_row, feats.loc[sk_id], features)
            true_label = feats.loc[sk_id, config.TARGET]
            thin = False
        else:
            overrides = sidebar_new_form(defaults)
            X = build_new_applicant_features(overrides, defaults=defaults, feature_names=features)
            true_label = None
            thin = True

    score_and_show(pipe, calibrator, cfg, explainer, X, true_label=true_label, thin_file=thin)


if __name__ == '__main__':
    main()