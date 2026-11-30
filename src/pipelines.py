"""
Các Pipeline tiền xử lý + mô hình.

NGUYÊN TẮC CHỐNG RÒ RỈ (leakage): mọi bước "học" từ dữ liệu (median để điền khuyết,
mean/std để scale, danh sách hạng mục để one-hot / category) đều nằm BÊN TRONG
sklearn Pipeline. Khi cross-validate, Pipeline chỉ được fit trên fold train, nên
fold validation không bao giờ "nhìn thấy" chính nó lúc tiền xử lý.

Hai cách biểu diễn dữ liệu:
- Mô hình cây boosting (LightGBM, XGBoost): giữ NaN và cột hạng mục dạng `category`
  (hai thư viện này xử lý trực tiếp) -> pipeline "tree".
- LogReg / MLP / RandomForest của sklearn: không nhận NaN/category -> điền khuyết,
  one-hot, (và scale với LogReg/MLP) -> pipeline "linear".
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def to_category(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi cột chữ (object) sang category và bool sang float. Không học gì từ dữ liệu."""
    df = df.copy()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('category')
    for col in df.select_dtypes(include=['bool']).columns:
        df[col] = df[col].astype(float)
    return df


class CleanNumeric(BaseEstimator, TransformerMixin):
    """Thay ±inf bằng NaN. Tỉ lệ chia cho 0 có thể sinh inf; SimpleImputer/LogReg sẽ lỗi với inf."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        num_cols = X.select_dtypes(include='number').columns
        X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)
        return X


class CategoryAligner(BaseEstimator, TransformerMixin):
    """
    Cố định danh sách hạng mục của từng cột category theo dữ liệu lúc fit.

    Vì sao cần? LightGBM/XGBoost mã hoá category thành số theo thứ tự hạng mục.
    Nếu fold validation / holdout / app có tập hạng mục khác (thiếu hoặc thừa),
    mã số sẽ lệch -> mô hình hiểu sai. Ta "đóng băng" hạng mục từ dữ liệu train;
    hạng mục chưa từng thấy sẽ thành NaN (mô hình cây xử lý như giá trị thiếu).
    """

    def fit(self, X, y=None):
        self.categories_ = {
            col: list(pd.Series(X[col]).dropna().astype(str).unique())
            for col in X.select_dtypes(include=['category', 'object']).columns
        }
        for col in self.categories_:
            self.categories_[col].sort()
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        X = X[list(self.feature_names_in_)].copy()  # cùng thứ tự cột như lúc train
        for col, cats in self.categories_.items():
            values = X[col].astype('object')
            values = values.where(values.isna(), values.astype(str))  # giữ NaN, còn lại -> chuỗi
            X[col] = pd.Categorical(values, categories=cats)
        return X


def make_tree_pipeline(model) -> Pipeline:
    """LightGBM / XGBoost: chỉ làm sạch inf + cố định category, giữ NaN."""
    return Pipeline([
        ('clean', CleanNumeric()),
        ('cats', CategoryAligner()),
        ('model', model),
    ])


def make_linear_pipeline(model, scale: bool = True) -> Pipeline:
    """
    LogReg / MLP (scale=True) và RandomForest (scale=False).
    - Số: điền median (bền với ngoại biên hơn mean), rồi StandardScaler nếu cần.
      LogReg/MLP tối ưu bằng gradient nên cần các biến cùng thang đo; cây thì không.
    - Hạng mục: điền giá trị phổ biến nhất rồi one-hot; handle_unknown='ignore'
      để hạng mục mới ở holdout/app không làm lỗi.
    """
    num_steps = [('impute', SimpleImputer(strategy='median'))]
    if scale:
        num_steps.append(('scale', StandardScaler()))
    pre = ColumnTransformer([
        ('num', Pipeline(num_steps), make_column_selector(dtype_include='number')),
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), make_column_selector(dtype_include=['category', 'object'])),
    ])
    return Pipeline([
        ('clean', CleanNumeric()),
        ('to_str', _CategoryToObject()),
        ('pre', pre),
        ('model', model),
    ])


class _CategoryToObject(BaseEstimator, TransformerMixin):
    """SimpleImputer(most_frequent) không nhận dtype category có NaN -> đổi sang object."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in X.select_dtypes(include=['category']).columns:
            X[col] = X[col].astype('object').where(X[col].notna(), np.nan)
        return X
