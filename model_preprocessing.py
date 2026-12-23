"""共用特徵前處理：Part 3 與 Part 4 使用同一套規則（補值、類別值轉字串、One-Hot）。"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


MAX_DENSE_BYTES = 512 * 1024 * 1024

# 這些模型不接受稀疏輸入（或未驗證其支援），需轉為稠密矩陣。
# CatBoost 是否支援 scipy 稀疏矩陣未能驗證，因此保守地一律轉為稠密。
DENSE_REQUIRED_MODELS = {
    "GaussianNB", "GradientBoostingClassifier", "GradientBoostingRegressor",
    "CatBoostClassifier",
}


def _as_strings(values):
    return np.asarray(values).astype(str)


def _normalize_categories(values):
    normalized = np.empty(np.shape(values), dtype=object)
    for index, value in np.ndenumerate(np.asarray(values, dtype=object)):
        normalized[index] = np.nan if pd.isna(value) else str(value)
    return normalized


class SparseToDense(BaseEstimator, TransformerMixin):
    """供不支援 sparse input 的模型使用，並在轉換前限制記憶體用量。"""

    def fit(self, values, y=None):
        return self

    def transform(self, values):
        if not hasattr(values, "toarray"):
            return values
        required = values.shape[0] * values.shape[1] * max(values.dtype.itemsize, 8)
        if required > MAX_DENSE_BYTES:
            raise ValueError(
                "類別欄位展開後，這個模型需要超過 512 MiB 的暫存記憶體。"
                "請減少高基數類別欄位，或改用支援稀疏資料的模型。"
            )
        return values.toarray()


def build_preprocessor(numeric_columns, categorical_columns, scale_numeric=False, dense_output=False):
    """建立特徵前處理 ColumnTransformer。

    scale_numeric：數值欄位是否做 StandardScaler。Part 4 的資料已由 Part_b 縮放，預設不再縮放；
                   Part 3 依各模型設定決定。
    dense_output：True 時輸出稠密矩陣（One-Hot 不稀疏、sparse_threshold=0）。
    """
    transformers = []
    if numeric_columns:
        if scale_numeric:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ])
        else:
            numeric_pipeline = SimpleImputer(strategy="median", keep_empty_features=True)
        transformers.append(("numeric", numeric_pipeline, list(numeric_columns)))
    if categorical_columns:
        category_pipeline = Pipeline([
            ("normalize", FunctionTransformer(_normalize_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("as_string", FunctionTransformer(_as_strings, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output)),
        ])
        transformers.append(("categorical", category_pipeline, list(categorical_columns)))
    return ColumnTransformer(
        transformers, remainder="drop",
        sparse_threshold=0.0 if dense_output else 1.0,
    )


def build_feature_pipeline(model, numeric_columns, categorical_columns):
    """Part 4 用：前處理＋（必要時轉稠密）＋模型。"""
    steps = [("preprocess", build_preprocessor(numeric_columns, categorical_columns))]
    if model.__class__.__name__ in DENSE_REQUIRED_MODELS:
        steps.append(("dense", SparseToDense()))
    steps.append(("model", model))
    return Pipeline(steps)
