"""Ghép hồ sơ mới (thin-file) thành đúng vector đặc trưng của mô hình.

Giá trị mặc định (trung vị / mode) được tính trên phần train, loại holdout,
rồi lưu vào artifacts/v2/app_defaults.json — không hard-code số.
Đặc trưng lịch sử (BUREAU_*/PREV_*/POS_*/INSTAL_*) luôn để NaN, trừ khi
caller chủ động truyền vào (không dùng trong chế độ form thủ công).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.build_features import create_app_features
from src.pipelines import to_category

HISTORY_PREFIXES = ("BUREAU_", "PREV_", "POS_", "INSTAL_")

# Cột không phải đặc trưng đầu vào khi lấy default từ application_train.
_SKIP_COLS = {config.ID_COL, config.TARGET}

FORM_FIELDS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CODE_GENDER",
    "NAME_FAMILY_STATUS",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "CNT_CHILDREN",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]


def is_history_feature(name: str) -> bool:
    return name.startswith(HISTORY_PREFIXES)


def default_path(version: str = "v2") -> Path:
    return config.artifacts_dir(version) / "app_defaults.json"


def load_defaults(version: str = "v2") -> dict:
    path = default_path(version)
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy chạy: python -m src.app_input"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_app_defaults(version: str = "v2") -> dict:
    """Tính trung vị (số) / mode (hạng mục) trên application_train, loại holdout."""
    holdout = set(json.loads((config.ARTIFACTS_DIR / "holdout_ids.json").read_text()))
    raw_path = config.RAW_DIR / "application_train.csv"
    df = pd.read_csv(raw_path)
    df = df.loc[~df[config.ID_COL].isin(holdout)].copy()
    n_train = int(len(df))

    values = {}
    kinds = {}
    choices = {}
    for col in df.columns:
        if col in _SKIP_COLS:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            med = s.median(skipna=True)
            values[col] = None if pd.isna(med) else (int(med) if pd.api.types.is_integer_dtype(s) else float(med))
            kinds[col] = "numeric"
        else:
            mode = s.mode(dropna=True)
            values[col] = None if mode.empty else (None if pd.isna(mode.iloc[0]) else str(mode.iloc[0]))
            kinds[col] = "categorical"
            uniques = (
                s.dropna().astype(str).value_counts().index.tolist()
            )
            choices[col] = uniques

    payload = {
        "n_train": n_train,
        "source": "application_train.csv, train split only (holdout IDs excluded)",
        "id_col": config.ID_COL,
        "values": values,
        "kinds": kinds,
        "choices": choices,
    }
    out = default_path(version)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _as_default_value(v):
    if v is None:
        return pd.NA
    return v


def _adjust_family(row: dict) -> None:
    """CNT_FAM_MEMBERS khớp số con + người nộp hồ sơ (+ vợ/chồng nếu đã kết hôn)."""
    children = int(row.get("CNT_CHILDREN") or 0)
    extra = 1 if str(row.get("NAME_FAMILY_STATUS", "")) in {"Married", "Civil marriage"} else 0
    row["CNT_FAM_MEMBERS"] = float(children + 1 + extra)


def build_new_applicant_features(
    overrides: dict,
    defaults: dict | None = None,
    feature_names: list[str] | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """
    Tạo một dòng đặc trưng cho hồ sơ mới (thin-file).

    overrides: các trường người dùng nhập (tuổi qua khóa 'AGE' hoặc 'DAYS_BIRTH';
    số năm làm việc qua 'YEARS_EMPLOYED' hoặc 'DAYS_EMPLOYED').
    EXT_SOURCE_* = None nghĩa là không có (NaN).
    """
    if defaults is None:
        defaults = load_defaults(version)
    if feature_names is None:
        feature_names = json.loads(
            (config.artifacts_dir(version) / "feature_names.json").read_text()
        )

    row = {col: _as_default_value(val) for col, val in defaults["values"].items()}

    overrides = dict(overrides)
    if "AGE" in overrides and "DAYS_BIRTH" not in overrides:
        age = overrides.pop("AGE")
        if age is not None and pd.notna(age):
            row["DAYS_BIRTH"] = -int(round(float(age) * 365))
    if "YEARS_EMPLOYED" in overrides and "DAYS_EMPLOYED" not in overrides:
        years = overrides.pop("YEARS_EMPLOYED")
        if years is None or (isinstance(years, float) and pd.isna(years)):
            row["DAYS_EMPLOYED"] = pd.NA
        else:
            row["DAYS_EMPLOYED"] = -int(round(float(years) * 365))

    for key, val in overrides.items():
        if val is None or (isinstance(val, float) and pd.isna(val)):
            row[key] = pd.NA
        else:
            row[key] = val

    _adjust_family(row)

    # ID giả chỉ để create_app_features chạy; không trùng khách thật.
    row[config.ID_COL] = int(overrides.get(config.ID_COL, -1))

    raw = pd.DataFrame([row])
    # Một số cột số có thể thành object vì pd.NA; convert nhẹ trước khi FE.
    for col in raw.columns:
        if col in defaults.get("kinds", {}) and defaults["kinds"][col] == "numeric":
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    app_fe = create_app_features(raw, version="v2")

    cat_path = config.artifacts_dir(version) / 'categorical_features.json'
    cat_spec = json.loads(cat_path.read_text(encoding='utf-8')) if cat_path.exists() else {}

    out = pd.DataFrame(index=app_fe.index)
    for col in feature_names:
        if col in cat_spec:
            if col in app_fe.columns:
                vals = app_fe[col].astype('object').where(app_fe[col].notna(), pd.NA)
            else:
                vals = pd.Series([pd.NA] * len(app_fe), index=app_fe.index)
            out[col] = pd.Categorical(vals, categories=list(cat_spec[col]))
        elif col in app_fe.columns:
            out[col] = pd.to_numeric(app_fe[col], errors='coerce')
        else:
            # Lịch sử hoặc cột không có trong raw: số thực NaN (không dùng pd.NA
            # kiểu object, nếu không to_category sẽ biến chúng thành category).
            out[col] = np.nan

    return to_category(out[feature_names])


def main() -> None:
    payload = build_app_defaults()
    n_num = sum(1 for k, t in payload["kinds"].items() if t == "numeric")
    n_cat = sum(1 for k, t in payload["kinds"].items() if t == "categorical")
    print(
        f"Wrote {default_path()}  (n_train={payload['n_train']:,}, "
        f"{n_num} numeric medians, {n_cat} categorical modes)"
    )


if __name__ == "__main__":
    main()